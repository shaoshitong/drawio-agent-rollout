"""Synchronous A14 policy boundary. Each local endpoint owns whole prompts."""

from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import hashlib, json, math, os, queue, time
import numpy as np
from meanflow_trace_v76 import version, rollout, prompt_info, LIMIT, VOCAB
from meanflow_replay_v76 import action_seed, A14_RUN, SHAPE, SAMPLING, cursor_after


def _policy(rows, cursor):
    if len(rows) != 256 or len({r["episode_id"] for r in rows}) != 256:
        raise ValueError("A14 requires 256 distinct prompts")
    if type(cursor) is not int or not 960 <= cursor < cursor_after(1000) or (cursor - 960) % 256:
        raise ValueError(("A14 cursor", cursor))
    if cursor == 960:
        from meanflow_runtime import run_name

        return run_name("original") + "-20"
    return f"{A14_RUN}-{20 + (cursor - 960) // 256}"


def _identity(rec, rows, cursor, policy, g, j):
    if (
        rec["policy"] != policy
        or rec["episode_id"] != rows[g]["episode_id"]
        or rec["canonical_gold"] != rows[g]["gold_sha"]
        or rec["group_idx"] != g
        or rec["slot"] != 5 * g + j
        or rec["seed"] != action_seed(cursor + g, j)
    ):
        raise ValueError(("mixed A14 trajectory", g, j))


def _generate(core, proc, eid, rows, cursor, policy, lanes, node, first, width, info):
    # One executor per endpoint. Never exchange unfinished group members or
    # schedule by output length. The two-stage sampler owns both seed and seed+1.
    count = len(lanes) * width * 5
    result = [None] * count
    done = tokens = 0
    lane_counts = [0] * len(lanes)
    pending = {}
    started = time.monotonic()
    for url, pool in lanes:
        if version(url) != policy:
            raise RuntimeError(("wrong policy at producer start", node, policy))
    try:
        for offset, prompt in enumerate(info):
            lane = offset // width
            url, pool = lanes[lane]
            g = first + offset
            for j in range(5):
                future = pool.submit(
                    rollout,
                    core,
                    proc,
                    eid,
                    rows[g],
                    g,
                    j,
                    action_seed(cursor + g, j),
                    url,
                    policy,
                    False,
                    prompt,
                )
                pending[future] = (lane, g, j)
        for future in as_completed(pending):
            lane, g, j = pending[future]
            rec = future.result()
            _identity(rec, rows, cursor, policy, g, j)
            i = 5 * (g - first) + j
            if result[i] is not None:
                raise ValueError(("duplicate slot", g, j))
            result[i] = rec
            lane_counts[lane] += 1
            tokens += rec["completion_tokens"]
            done += 1
            if done % 64 == 0 or done == count:
                seconds = max(time.monotonic() - started, 1.0e-9)
                print(
                    "A14_ROLLOUT",
                    json.dumps(
                        dict(
                            node=node,
                            policy=policy,
                            done=done,
                            total=count,
                            lanes=lane_counts,
                            tokens=tokens,
                            elapsed_s=round(seconds, 3),
                            samples_per_s=round(done / seconds, 3),
                            tokens_per_s=round(tokens / seconds, 2),
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
    except BaseException:
        for future in pending:
            future.cancel()
        raise
    if done != count or lane_counts != [width * 5] * len(lanes):
        raise RuntimeError(("incomplete A14 batch", node, done, count, lane_counts))
    for url, pool in lanes:
        if version(url) != policy:
            raise RuntimeError(("wrong policy at producer end", node, policy))
    return result


def sample_half(core, proc, eid, rows, cursor, policy, urls, node, concurrency=96):
    if type(node) is not int or node not in (0, 1, 2, 3) or type(concurrency) is not int or concurrency <= 0:
        raise ValueError(("A14 sampling topology", node, concurrency))
    if (
        isinstance(urls, (str, bytes))
        or len(urls) != 2
        or any(not isinstance(u, str) or not u.strip("/") for u in urls)
        or len({u.rstrip("/") for u in urls}) != 2
    ):
        raise ValueError("two distinct local endpoints required")
    if cursor == 960 or policy != _policy(rows, cursor):
        raise ValueError(("A14 behavior mismatch", node, policy))
    first = node * 64
    with ThreadPoolExecutor(min(48, concurrency), thread_name_prefix="meanflow_prompt") as prompts:
        info = list(prompts.map(lambda r: prompt_info(core, proc, r), rows[first : first + 64]))
    with (
        ThreadPoolExecutor(concurrency, thread_name_prefix="meanflow_lane0") as a,
        ThreadPoolExecutor(concurrency, thread_name_prefix="meanflow_lane1") as b,
    ):
        return _generate(
            core, proc, eid, rows, cursor, policy, [(urls[0], a), (urls[1], b)], node, first, 32, info
        )


def _write_actions(f, meta, rows):
    import zipfile

    assert len(rows) == 1280
    with zipfile.ZipFile(f, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        with archive.open("meta.npy", "w", force_zip64=True) as member:
            np.lib.format.write_array(member, np.array(json.dumps(meta, allow_nan=False)), allow_pickle=False)
        for key in ("ids", "mu", "lengths", "choices"):
            dtype = np.dtype(np.float32 if key == "mu" else np.int32)
            size = sum(len(row[key]) for row in rows)
            descr = dict(descr=np.lib.format.dtype_to_descr(dtype), fortran_order=False, shape=(size,))
            with archive.open(key + ".npy", "w", force_zip64=True) as member:
                np.lib.format.write_array_header_1_0(member, descr)
                for i, row in enumerate(rows):
                    a = row[key]
                    if row["slot"] != i or a.ndim != 1 or a.dtype != dtype or not a.flags.c_contiguous:
                        raise ValueError(("invalid action layout", i, key))
                    # Iterate over byte views, including when one array exceeds 4 GiB.
                    b = memoryview(a).cast("B")
                    for j in range(0, len(b), 16 << 20):
                        part = b[j : j + (16 << 20)]
                        if member.write(part) != len(part):
                            raise IOError("short write in action member")


class Batch:
    def __init__(self, run, update, behavior, cursor, rows, folder, receipt=None):
        if (
            receipt is not None
            or run != A14_RUN
            or type(update) is not int
            or not 21 <= update <= 1000
            or type(behavior) is not int
            or behavior != update - 1
            or cursor != cursor_after(behavior)
        ):
            raise ValueError(("invalid A14 update or replay", run, update, behavior, cursor))
        self.version = _policy(rows, cursor)
        self.run = run
        self.update = update
        self.behavior = behavior
        self.receipt = None
        self.restored_prefetch = False
        self.cursor = cursor
        self.rows = rows
        self.folder = folder
        self.q = queue.Queue(maxsize=256)
        self.consumed = False
        self.future = None
        self.started = None
        self.finished = None
        self.available = []
        self.used = []
        self.records = {}
        self.tickets = []

    def _join(self, proc, records, elapsed, storage):
        if not math.isfinite(elapsed) or elapsed < 0 or len(records) != 1280 or self.records:
            raise ValueError("invalid A14 assembly")
        # Verify ownership before opening the CPU window. Keep exact references
        # to the four native arrays and all critic fields, even across hosts.
        by_slot = [None] * 1280
        for rec in records:
            slot = rec["slot"]
            if type(slot) is not int or not 0 <= slot < 1280 or by_slot[slot] is not None:
                raise ValueError(("invalid A14 slot", slot))
            _identity(rec, self.rows, self.cursor, self.version, *divmod(slot, 5))
            n = rec["completion_tokens"]
            f = rec["forced_n"]
            if not (
                0 < rec["first_n"] <= n
                and f >= 0
                and 0 < rec["prompt_tokens"] <= LIMIT - n - f
                and n + f == len(rec["ids"]) == len(rec["mu"]) == len(rec["lengths"])
                and int(rec["lengths"].sum(dtype=np.int64)) == len(rec["choices"])
            ):
                raise ValueError(("incomplete A14 actions", slot))
            for key in ("ids", "mu", "lengths", "choices"):
                a = rec[key]
                if (
                    a.ndim != 1
                    or a.dtype != np.dtype(np.float32 if key == "mu" else np.int32)
                    or not a.flags.c_contiguous
                ):
                    raise ValueError(("invalid action layout", slot, key))
            by_slot[slot] = rec
        self.finished = time.monotonic()
        self.started = self.finished - elapsed
        self.records = dict(enumerate(by_slot))
        import meanflow_d5_online as d5

        self.window = d5.Window("train", self.rows)
        try:
            for rec in by_slot:
                self.window.push(rec, proc.tokenizer)
        except BaseException:
            stream = getattr(getattr(self.window, "proc", None), "stdin", None)
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except BrokenPipeError:
                    pass
            raise
        for g in range(256):
            self.available.append((g, self.finished))
            self.q.put_nowait(by_slot[5 * g : 5 * g + 5])
        self.tickets.append(storage.submit(self.save))

    def reload(self, receipt, core, proc):
        raise ValueError("A14 does not reload sampled actions")

    def save(self):
        # One packed archive of actions and actual behavior probabilities per learner batch.
        folder = self.folder / "meanflow_actions"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = folder / f"actions-{self.update:05d}.npz"
        tmp = path.with_suffix(".npz.tmp")
        rows = [self.records[i] for i in range(1280)]
        keys = (
            "r_picture",
            "picture",
            "picture_targets",
            "native_graph",
            "gold_index",
            "repair",
            "finish_reason",
            "cut",
            "object_spans",
            "canonical_pred",
            "canonical_target",
            "canonical_match",
            "canonical_strict",
            "canonical_gold",
            "canonical_status",
            "think_detail",
            "slot",
            "episode_id",
            "policy",
            "seed",
            "completion_tokens",
            "prompt_tokens",
            "first_n",
            "forced_n",
            "stop_reason",
            "stop_detail",
            "global_reward",
            "critic_reward",
            "budget_penalty",
            "r_compile",
            "r_box",
            "r_style",
            "r_label",
            "r_recall",
        )
        meta = dict(
            **SHAPE,
            run=self.run,
            behavior=self.behavior,
            step=self.update,
            cursor=self.cursor,
            order=[i for i, t in self.available],
            mode="selected-nucleus-v2",
            max_seq_len=LIMIT,
            support_cap=VOCAB,
            top_k=VOCAB,
            replay=None,
            behavior_source=rows[0]["policy"],
            transport="native-full-transport-v23",
            max_choices=max(int(rec["lengths"].max()) for rec in rows),
            **SAMPLING,
            samples=[{k: rec[k] for k in keys} for rec in rows],
        )
        assert not path.exists()
        with tmp.open("xb") as f:
            _write_actions(f, meta, rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        return digest

    def arrivals(self, at):
        assert not self.consumed
        self.consumed = True
        for _ in range(256):
            while True:
                try:
                    group = self.q.get(timeout=0.5)
                    break
                except queue.Empty:
                    if self.future.done():
                        self.future.result()
            self.used.append((group[0]["group_idx"], time.monotonic()))
            yield from group
        self.future.result()
        assert self.q.empty()
        yield max(0.0, self.finished - at)

    def wait(self):
        self.future.result()
        assert self.finished and len(self.tickets) == 1 and len(self.records) == 1280
        return self.tickets[0].result()

    def stats(self):
        assert len(self.used) == len(self.available) == 256
        delay = [b - a for (i, a), (j, b) in zip(self.available, self.used, strict=True) if i == j]
        assert len(delay) == 256 and min(delay) >= 0
        return dict(
            restored_prefetch=self.restored_prefetch,
            behavior=self.behavior,
            staleness=self.update - 1 - self.behavior,
            source_rollout_s=None if self.receipt else self.finished - self.started,
            replay_load_s=self.finished - self.started if self.receipt else None,
            replayed=self.receipt is not None,
            source_policy=self.records[0]["policy"],
            source_action_sha=(self.receipt["sha"] if self.receipt else None),
            mean_group_age_s=sum(delay) / 256,
            max_group_age_s=max(delay),
            group_ready_s=[t - self.started for g, t in self.available],
        )


def assemble(core, proc, rows, records, elapsed, run, step, cursor, folder):
    batch = Batch(run, step, step - 1, cursor, rows, folder)
    storage = ThreadPoolExecutor(1, thread_name_prefix="meanflow_store")
    try:
        batch._join(proc, records, elapsed, storage)
    finally:
        # Retain the ticket. wait() propagates I/O failures and returns the
        # actual packed archive digest before the learner can commit.
        storage.shutdown(wait=False)
    batch.future = Future()
    batch.future.set_result(None)
    return batch
