"""A14. Eight resident TP4 lanes and a CPU-staged handoff; sampling never overlaps an update."""

import os, time, tempfile, pickle, traceback, hashlib, re
import numpy as np
import torch, torch.distributed as dist
import meanflow_motor_v76 as m
import meanflow_link_v76 as link
import meanflow_park_v76 as parking

if not __debug__:
    raise RuntimeError("A14 requires safety checks enabled")
from meanflow_slots_v76 import assemble
from pathlib import Path as P

ACTIVE = {}
LEADS = (0, 8, 16, 24)
WORLD = 32


def plan(hand, rank):
    node = rank // 8
    cfg = hand["engine_build"]
    q = cfg["guards"][node]
    assert hand["destination"] == m.RUN and hand["source_manifest_sha"] == m.PARENT_PIN
    assert cfg["resident_engines"] is True and cfg["weight_transport"] == "cpu_staged_nccl"
    assert len(cfg["lanes"]) == len(cfg["guards"]) == 4 and cfg["world"] == WORLD
    for lanes in cfg["lanes"]:
        assert [x["lane"] for x in lanes] == [0, 1] and [x["port"] for x in lanes] == list(m.ports())
        assert len({x["job"][0] for x in lanes}) == 2
    assert q["node"] == node and q["host"] == hand["workers"][node]
    assert hand["concurrency"] == 96 and cfg["layout"] == "tp4" and cfg["port"] == m.ports()[0]
    assert (hand["num_prompts"], hand["group_size"], hand["response_count"]) == (256, 5, 1280)
    assert dist.get_rank() == rank and dist.get_world_size() == WORLD
    return q


def receipt(hand):
    from meanflow_runtime import source_record

    s = source_record()
    assert s["modules"] == hand["modules"] and s["role"] == "learner"
    assert s["sha256"]["meanflow_phase_v76.py"] == m.sha(m.regular(P(__file__)).read_bytes())
    return s


def exchange(ctrl, tag, value):
    data = [None] * WORLD
    dist.all_gather_object(data, (tag, value), group=ctrl)
    assert all(t == tag for t, _ in data), tag
    return [v for _, v in data]


def _failure(exc):
    # Keep private renderer output and paths in the owning worker's protected log.
    frame = traceback.extract_tb(exc.__traceback__, limit=-1)
    if not frame:
        return type(exc).__name__
    return (type(exc).__name__, frame[0].name, frame[0].lineno)


def leaders(rank, ctrl, tag, func):
    result = None
    if rank in LEADS:
        try:
            result = (True, func())
        except Exception as ex:
            result = (False, _failure(ex))
            print("PHASE_ERROR", tag, rank, result[1], flush=True)
    entries = exchange(ctrl, tag, result)
    assert all((i in LEADS) == (x is not None) for i, x in enumerate(entries))
    if not all(entries[i][0] for i in LEADS):
        raise RuntimeError((tag, [(i, entries[i][1]) for i in LEADS if not entries[i][0]]))
    return [entries[i][1] for i in LEADS]


def first(hand, node):
    cfg = hand["engine_build"]
    doc = m.gate(cfg, node)
    assert hand["step"] == m.START and hand["start_policy"] == m.POLICY0
    assert doc["workers"] == hand["workers"] and doc["version"] == hand["weight_version"]
    docs = doc["first"]["halves"]
    assert all(d["image_sha"] == hand["images"] and d["dataset_sha"] == hand["data"] for d in docs)
    if node == 0:
        assert m.verify_first_files(docs)
    return dict(halves=docs, ids_sha=docs[0]["ids_sha"])


def local(rank, ctrl, tag, func, report=lambda x: None):
    """Synchronize local work and propagate failures without gathering tensors."""
    value = summary = error = None
    try:
        value = func()
        summary = report(value)
    except Exception as ex:
        error = _failure(ex)
        print("PHASE_ERROR", tag, rank, error, flush=True)
    peers = exchange(ctrl, tag, (rank, error, summary))
    assert [x[0] for x in peers] == list(range(WORLD))
    bad = [(i, e) for i, e, _ in peers if e is not None]
    if bad:
        raise RuntimeError((tag, bad))
    return value, [x[2] for x in peers]


def _lanes(hand, rank):
    return hand["engine_build"]["lanes"][rank // 8]


def _folder(step):
    # Never change the signed producer's first capture at workdir(20).
    assert type(step) is int and 20 <= step <= 1000
    return m.LOCAL / "meanflow_phase" / f"step-{step:05d}"


def _record(rank, hand, ctrl, step, phase, stats):
    assert phase in ("parked", "restored") and len(stats) == WORLD
    for i, s in enumerate(stats):
        assert s["phase"] == phase and s["rank"] == i and s["device"] == "cuda:" + str(i % 8)
        assert s["storage_bytes"] == s["parked_bytes"] > 0
        if phase == "restored":
            assert s["restored_bytes"] == s["storage_bytes"]
            assert s["verified_bytes"] == (s["storage_bytes"] if s["verify"] else 0)
            if step == 20:
                assert s["verify"] and re.fullmatch("[0-9a-f]{64}", s["backup_sha256"])
        if step > 20 and phase == "restored":
            assert s["bound_snapshot_step"] == step

    def save():
        q = plan(hand, rank)
        lanes = _lanes(hand, rank)
        assert m.ownership(q, lanes, step)
        proof = dict(
            run=m.RUN,
            node=rank // 8,
            policy=step,
            phase=phase,
            transfer_sha256=ACTIVE["transfer"],
            jobs=[x["job"] for x in lanes],
            ranks=stats[rank : rank + 8],
        )
        m.write(_folder(step) / ("meanflow_" + phase + ".json"), proof)
        return True

    assert leaders(rank, ctrl, ("record", step, phase), save) == [True] * 4


def _park(rank, hand, ctrl, step, opt, trainable):
    assert "handle" not in ACTIVE

    def move():
        try:
            h = parking.park(opt, trainable)
        except parking.ParkError as e:
            if e.handle is not None:
                ACTIVE["handle"] = e.handle
            raise
        ACTIVE["handle"] = h
        return dict(h.stats, rank=rank)

    try:
        _, stats = local(rank, ctrl, ("park", step), move, lambda s: s)
        assert all(s["after_park"]["free_bytes"] > 90000 * (1 << 20) for s in stats)
        _record(rank, hand, ctrl, step, "parked", stats)
    except Exception:
        # No engine has been resumed yet. If an individual park failed, return
        # every successful shard to its original owner and end this attempt.
        def rollback():
            if "handle" in ACTIVE:
                parking.restore(opt, trainable, ACTIVE["handle"])
                del ACTIVE["handle"]

        local(rank, ctrl, ("park_rollback", step), rollback)
        raise
    print(
        "ACTOR_ON_HOST",
        rank,
        step,
        stats[rank]["parked_bytes"],
        stats[rank]["after_park"]["free_bytes"],
        flush=True,
    )


def _switch(rank, hand, ctrl, step, mode):
    # Resume the previous policy, then transfer. Release the newly served one
    # only after all four collectors and any fixed-set evaluation are entirely idle.
    assert "handle" in ACTIVE and mode in ("resume", "release")
    policy = ACTIVE["step"]
    checksum = ACTIVE["policy"]
    assert policy == (max(20, step - 1) if mode == "resume" else step)

    def change():
        q = plan(hand, rank)
        lanes = _lanes(hand, rank)
        proof = m.switch(q, lanes, policy, checksum, mode)
        assert proof["jobs"] == [x["job"] for x in lanes] and proof["node"] == rank // 8
        assert proof["policy"] == policy and proof["checksum"] == checksum and proof["mode"] == mode
        assert proof["version"] == m.RUN + "-" + str(policy) and proof["run"] == m.RUN
        assert len(proof["delta"]) == len(proof["free"]) == len(proof["util"]) == 8
        assert min(proof["delta"]) > 65000 and min(proof["util"]) >= 20
        m.write(
            _folder(step) / ("meanflow_" + mode + ".json"),
            dict(proof, target_policy=step, transfer_sha256=ACTIVE["transfer"]),
        )
        return proof["node"]

    assert leaders(rank, ctrl, (mode, step), change) == [0, 1, 2, 3]


def _release_activations(rank):
    # At a training to inference boundary all backwards and the optimizer
    # update have finished. No in-flight DMA may still reference a page.
    import gc
    from meanflow_budget_v15 import pool, host_status

    torch.cuda.synchronize()
    before = host_status()
    size = sum(page.numel() * page.element_size() for page in pool.pages)
    assert size == before["pages"] * (512 << 20) and len(pool.pages) <= 144
    pool.pages.clear()
    gc.collect()
    torch.accelerator.memory.empty_host_cache()
    after = host_status()
    assert after["pages"] == 0
    return dict(rank=rank, bytes=size, before=before, after=after)


def _finish_backward(rank, ctrl, step):
    # Each rank owns a distinct host allocator. Agree before testing RAM on
    # either leader. Do not change the capacity checks in link or parking.
    _, stats = local(
        rank, ctrl, ("release_activations", step), lambda: _release_activations(rank), lambda s: s
    )

    def memory():
        report = stats[rank : rank + 8]
        assert [z["rank"] for z in report] == list(range(rank, rank + 8))
        print(
            "ACTIVATION_RELEASE",
            step,
            rank,
            "pages",
            [z["before"]["pages"] for z in report],
            "bytes",
            sum(z["bytes"] for z in report),
            "pinned_before",
            sum(z["before"]["pinned"] for z in report),
            "pinned_after",
            sum(z["after"]["pinned"] for z in report),
            "available",
            link._host_room(),
            "required",
            11 * link.ELEMENTS + link.HOST_RESERVE,
            "host",
            report[0]["after"],
            flush=True,
        )
        return True

    assert leaders(rank, ctrl, ("room_after_backward", step), memory) == [True] * 4


def stage(rank, hand, ctrl, step, trainable, plans):
    assert "handle" not in ACTIVE and 20 <= step <= 1000
    assert (step == 20 and "consumed" not in ACTIVE and ACTIVE["step"] == 20) or (
        step > 20 and ACTIVE["step"] == step - 1 and ACTIVE["consumed"] == step
    )

    def check():
        q = plan(hand, rank)
        assert m.ownership(q, _lanes(hand, rank), ACTIVE["step"])
        folder = _folder(step)
        assert m.absent(folder) and min(m.pulse(q)) >= 20
        return True

    assert leaders(rank, ctrl, ("stage_ready", step), check) == [True] * 4
    if step > 20:
        _finish_backward(rank, ctrl, step)
    staged, transfer = link.stage(rank, trainable, plans, ctrl)
    assert re.fullmatch("[a-f0-9]{64}", transfer) and transfer != ACTIVE.get("transfer")
    assert len(staged) == (1304 if rank in link.SENDERS else 0)
    return staged, transfer


def _room(rank, hand, ctrl, step, staged):
    # The observed KV, weights and graph footprint belongs to each physical GPU.
    # Include the largest unsplittable transport bucket, including large embeddings.
    def verify():
        import math

        plan(hand, rank)
        lanes = _lanes(hand, rank)
        previous = (
            m.HOME / "meanflow_sleep.json" if step == 20 else _folder(step - 1) / "meanflow_release.json"
        )
        d = m.load(previous)
        assert d["mode"] == "release" and d["run"] == m.RUN and d["policy"] == max(20, step - 1)
        assert d["jobs"] == [v["job"] for v in lanes] and d["checksum"] == ACTIVE["policy"]
        assert len(staged) == 1304 and len(d["delta"]) == 8
        spec = {k: (tuple(t.shape), "BF16") for k, t in staged.items()}
        peak = max(
            sum(math.prod(spec[k][0]) * 2 for k in group)
            for group in link.bus.buckets(spec, limit=link.TARGET)
        )
        reserve = (peak + link.GPU_RESERVE + (1 << 20) - 1) >> 20
        available = m.query("memory.free")
        margin = min(f - size - reserve for f, size in zip(available, d["delta"], strict=True))
        if margin < 0:
            raise RuntimeError(("insufficient capacity before wake", available, d["delta"], reserve, margin))
        return margin

    assert min(leaders(rank, ctrl, ("resume_capacity", step), verify)) >= 0


def start(rank, hand, ctrl, step, staged, transfer, opt, trainable):
    assert "handle" not in ACTIVE and step == max(20, ACTIVE.get("consumed", 20))
    assert ACTIVE["step"] == max(20, step - 1)
    assert all(x == transfer for x in exchange(ctrl, ("transfer_id", step), transfer))
    ACTIVE["transfer"] = transfer
    version = m.RUN + "-" + str(step)
    try:
        _park(rank, hand, ctrl, step, opt, trainable)
        _room(rank, hand, ctrl, step, staged)
        _switch(rank, hand, ctrl, step, "resume")
        link.deliver(rank, ctrl, staged, version)
    finally:
        # No sender should retain a second full BF16 model during sampling.
        staged.clear()
    q = plan(hand, rank)
    lanes = _lanes(hand, rank)
    served = leaders(rank, ctrl, ("serving", step), lambda: m.serving(q, lanes, step))
    a = served[0]
    assert served == [a] * 4 and re.fullmatch("[0-9a-f]{64}", a)
    if step == 20:
        assert a == ACTIVE["policy"] == m.POLICY0
    else:
        assert a != ACTIVE["policy"], ("unchanged served weights", step)
    if step == 21:

        def confirm_updated():
            sleeping = m.switch(q, lanes, step, a, "release")
            awake = m.switch(q, lanes, step, a, "resume")
            assert (
                sleeping["jobs"] == awake["jobs"] == [x["job"] for x in lanes]
                and m.serving(q, lanes, step, a) == a
            )
            m.write(
                _folder(step) / "meanflow_first_update.json",
                dict(sleep=sleeping, wake=awake, checksum=a, transfer_sha256=transfer),
            )
            return a

        assert leaders(rank, ctrl, "first_updated_roundtrip", confirm_updated) == [a] * 4
        if rank == 0:
            print("FIRST_UPDATED_ROUNDTRIP", a, flush=True)

    def publish():
        if step > 20:
            return m.announce(q, lanes, step, a, transfer)
        # Do not use m.workdir(20) for new receipts.
        pub = dict(
            run=m.RUN,
            policy=step,
            checksum=a,
            versions=[version] * 2,
            transfer_sha256=transfer,
            jobs=[x["job"] for x in lanes],
            util=m.pulse(q),
            time=time.time(),
        )
        assert m.serving(q, lanes, step, a) == a
        m.write(_folder(step) / "meanflow_published.json", pub)
        return pub

    pubs = leaders(rank, ctrl, ("published", step), publish)
    for i, pub in enumerate(pubs):
        assert (
            pub["run"] == m.RUN
            and pub["policy"] == step
            and pub["checksum"] == a
            and pub["transfer_sha256"] == transfer
        )
        assert (
            pub["versions"] == [version] * 2
            and pub["jobs"] == [x["job"] for x in _lanes(hand, 8 * i)]
            and min(pub["util"]) >= 20
        )
    ACTIVE.update(step=step, policy=a)
    if rank == 0:
        print("ACTIVE_EIGHT_CHECKED", step, a, transfer, flush=True)
    return a


def retire(rank, hand, ctrl, step):
    assert step == ACTIVE["step"] and "handle" in ACTIVE
    _switch(rank, hand, ctrl, step, "release")

    def recover():
        h = ACTIVE["handle"]
        result = parking.restore(h.opt, h.trainable, h)
        del ACTIVE["handle"]
        return dict(result, rank=rank)

    _, stats = local(rank, ctrl, ("restore", step), recover, lambda s: s)
    _record(rank, hand, ctrl, step, "restored", stats)
    print(
        "ACTOR_RESTORED", rank, step, stats[rank]["restored_bytes"], stats[rank]["verified_bytes"], flush=True
    )


def initial(rank, hand, ctrl, opt, trainable, plans):
    assert not ACTIVE
    q = plan(hand, rank)
    s = receipt(hand)

    def begin():
        assert m.ownership(q, _lanes(hand, rank), 20)
        return first(hand, rank // 8)

    starts = leaders(rank, ctrl, "initial", begin)
    a = starts[0]
    assert starts == [a] * 4
    ACTIVE.update(step=20, policy=m.POLICY0, code=s["code"], release=s["release"], first=a)
    if rank == 0:
        print("FIRST_CAPTURE_VERIFIED", a["ids_sha"], [x["tokens"] for x in a["halves"]], flush=True)
    t = time.monotonic()
    staged, transfer = stage(rank, hand, ctrl, 20, trainable, plans)
    ACTIVE["initial_export_s"] = time.monotonic() - t
    t = time.monotonic()
    digest = start(rank, hand, ctrl, 20, staged, transfer, opt, trainable)
    del staged
    assert digest == m.POLICY0
    retire(rank, hand, ctrl, 20)
    ACTIVE["initial_start_s"] = time.monotonic() - t
    assert "handle" not in ACTIVE and ACTIVE["step"] == 20
    return digest


def checkpoint(rank, ctrl, step, cursor, hot, guard, opt, policy, snap):
    assert (
        step == ACTIVE["step"]
        and 21 <= step <= 1000
        and cursor == 960 + (step - 20) * 256
        and policy == ACTIVE["policy"]
    )
    assert hot["transfer_sha256"] == ACTIVE["transfer"]
    # Bind all 32 snapshots before any writer can publish a rank file.
    bound, _ = local(rank, ctrl, ("bind", step), lambda: parking.bind_snapshot(ACTIVE["handle"], snap))

    def submit():
        guard.save(
            step, cursor, hot if rank == 0 else None, opt, policy if rank == 0 else None, None, snap=bound
        )
        assert opt.local_writer is not None

    local(rank, ctrl, ("save", step), submit)


class Records(pickle.Unpickler):
    def find_class(self, module, name):
        # Only the collector's NumPy buffers and native Python containers are data.
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if module in ("numpy.core.numeric", "numpy._core.numeric") and name == "_frombuffer":
            return np._core.numeric._frombuffer if hasattr(np, "_core") else np.core.numeric._frombuffer
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in (
            "scalar",
            "_reconstruct",
        ):
            return getattr(np._core.multiarray if hasattr(np, "_core") else np.core.multiarray, name)
        if module == "pathlib" and name == "PosixPath":
            return P
        if module == "collections" and name in ("OrderedDict", "defaultdict", "Counter"):
            import collections

            return getattr(collections, name)
        if module == "builtins" and name in ("int", "list", "dict", "set", "float"):
            import builtins

            return getattr(builtins, name)
        raise pickle.UnpicklingError(("unexpected type", module, name))


def decode(f, d, base):
    f.seek(0)
    assert (
        os.fstat(f.fileno()).st_size == d["bytes"]
        and hashlib.file_digest(f, "sha256").hexdigest() == d["sha256"]
    )
    f.seek(0)
    rows = Records(f).load()
    count = 640 if d["step"] == 21 else 320
    assert d["count"] == count and base == d["node"] * count and d["protocol"] == 5
    assert not f.read(1) and type(rows) is list and len(rows) == count
    assert [r["slot"] for r in rows] == list(range(base, base + count))
    assert all(r["policy"] == d["weight_version"] and r["group_idx"] == r["slot"] // 5 for r in rows)
    assert sum(r["completion_tokens"] for r in rows) == d["tokens"]
    assert sum(len(r["ids"]) for r in rows) == d["actions"]
    return rows


def transport(rank, ctrl, step, docs):
    """Read the sealed first action archive, then exchange four contiguous shards.

    Each node owns two TP4 lanes. Only rank 0 unpickles the inputs. Every sender
    and the receiver enter the same Gloo agreement after each transfer. Finish
    all receives before parsing any remote shard so a decode error cannot strand
    the remaining senders.
    """
    from contextlib import ExitStack

    assert dist.get_backend(ctrl) == "gloo"
    if step == 21:
        assert m.verify_first(docs)
        if rank != 0:
            return None
        records = []
        for i, d in enumerate(docs):
            with m.archived(i, docs).open("rb") as f:
                records.extend(decode(f, d, i * 640))
        return records
    assert len(docs) == 4
    folder = m.batchdir(step)
    with ExitStack() as stack:

        def prepare():
            if rank not in LEADS:
                return None
            buf = torch.empty(32 << 20, dtype=torch.uint8, device="cpu")
            view = memoryview(buf.numpy())
            node = rank // 8
            own = stack.enter_context(m.regular(folder / f"half-{node}.pkl").open("rb"))
            assert os.fstat(own.fileno()).st_size == docs[node]["bytes"]
            sinks = [own]
            if rank == 0:
                import shutil

                assert shutil.disk_usage(folder).free > sum(d["bytes"] for d in docs[1:])
                for i in range(1, 4):
                    incoming = stack.enter_context(
                        tempfile.TemporaryFile(mode="w+b", dir=folder, prefix="meanflow_recv_", suffix=".tmp")
                    )
                    sinks.append(incoming)
            return buf, view, sinks

        bundle, _ = local(rank, ctrl, ("receive_ready", step), prepare)
        for i in range(1, 4):

            def exchange_one():
                src = LEADS[i]
                if rank not in (0, src):
                    return None
                buf, view, sinks = bundle
                size = docs[i]["bytes"]
                tag = step * 4 + i
                if rank == src:
                    f = sinks[0]
                    for j in range(0, size, len(view)):
                        n = min(len(view), size - j)
                        assert f.readinto(view[:n]) == n
                        dist.send(buf[:n], dst=0, group=ctrl, tag=tag)
                    assert not f.read(1)
                else:
                    f = sinks[i]
                    for j in range(0, size, len(view)):
                        n = min(len(view), size - j)
                        sender = dist.recv(buf[:n], src=src, group=ctrl, tag=tag)
                        assert sender == src and f.write(view[:n]) == n
                    f.flush()
                return size

            _, counts = local(rank, ctrl, ("receive_done", step, i), exchange_one, lambda v: v)
            assert counts == [docs[i]["bytes"] if r in (0, LEADS[i]) else None for r in range(WORLD)]
        if rank == 0:
            records = []
            for i, f in enumerate(bundle[2]):
                records.extend(decode(f, docs[i], i * 320))
            return records
    return None


_agree_all = local


def batch(rank, hand, ctrl, step, cursor, rows, core, proc, eid, local):
    assert step == ACTIVE["step"] + 1 and 21 <= step <= 1000 and cursor == 960 + (step - 21) * 256
    assert P(local) == m.LOCAL and ACTIVE.get("consumed", 20) == step - 1
    q = plan(hand, rank)
    initial_batch = step == 21
    assert ("handle" in ACTIVE) == (not initial_batch)
    assert ("first" in ACTIVE) == initial_batch
    if initial_batch:
        docs = ACTIVE.pop("first")["halves"]
        assert m.verify_first(docs)
    else:
        code = ACTIVE["code"]
        docs = leaders(
            rank, ctrl, ("collect", step), lambda: m.collect(q, _lanes(hand, rank), step - 1, code)
        )
        assert m.verify_pair(docs, step, code)
        assert all(x["release"] == ACTIVE["release"] for x in docs)

    def verify_identity():
        assert len(rows) == len({r["episode_id"] for r in rows}) == 256
        width = 128 if initial_batch else 64
        hashes = [
            m.sha(m.encode([r["episode_id"] for r in sub]))
            for sub in [rows] + [rows[i : i + width] for i in range(0, 256, width)]
        ]
        assert hashes == [docs[0]["ids_sha"]] + [x["half_ids_sha"] for x in docs]
        assert all(d["image_sha"] == hand["images"] and d["dataset_sha"] == hand["data"] for d in docs)
        return hashes

    identities = leaders(rank, ctrl, ("identities", step), verify_identity)
    assert len(identities) == 4 and all(x == identities[0] for x in identities)
    if not initial_batch:
        retire(rank, hand, ctrl, step - 1)

    # The native training API uses the parameter name local. Capture the
    # all-rank agreement helper independently of that path argument.
    def transfer():
        records = transport(rank, ctrl, step, docs)
        if rank != 0:
            assert records is None
            return None
        assert len(records) == 1280
        elapsed = max(float(d["elapsed"]) for d in docs)
        o = assemble(core, proc, rows, records, elapsed, m.RUN, step, cursor, P(local))
        assert len(o.records) == 1280 and o.version == docs[0]["weight_version"]
        return o

    result, counts = _agree_all(
        rank, ctrl, ("transfer", step), transfer, lambda x: None if x is None else len(x.records)
    )
    assert counts == [1280] + [None] * (WORLD - 1)
    ACTIVE["consumed"] = step
    if rank == 0:
        print(
            "ALL_ACTIONS_READY", step, len(rows), len(result.records), [d["tokens"] for d in docs], flush=True
        )
    return result


def finish(rank, hand, ctrl, step):
    assert step == ACTIVE["step"] == 1000
    retire(rank, hand, ctrl, step)
    ACTIVE.clear()
