"""One A14 node, two loopback engines. CPU only. The JSON receipt commits the pickle."""

import argparse, fcntl, hashlib, json, math, os, pickle, random, re, stat, time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from meanflow_runtime import (
    checked_root,
    directory,
    run_name,
    source_record,
    load_config,
    load_data,
    ports,
    endpoint,
    pin,
)

RT = checked_root()
RUN = run_name()
PARENT = run_name("parent")
PARENT_PIN = pin("parent_manifest")
PARENT_POLICY = pin("parent_policy")
PARENT_SIG = pin("parent_signature")
EXPECTED_TRAIN = load_config()["score"]["train_sha256"]
EXPECTED_IMAGES = pin("images")
PROFILE = "v31_c6"
LR = 1.0e-6
THINKING = 0.2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _report(tag, info):
    print(tag, _json(info).decode(), flush=True)


def _regular(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(("not a local regular file", str(path)))
    return path


def _processor_assets(model):
    # Read processor resources and the commit markers only. The existing B12
    # checkpoint verifier owns the large model and optimizer tensors.
    parent = model.parent
    if (
        model != directory("resume") / "hf"
        or parent.name != "step-00020"
        or model.resolve(strict=True) != model
        or not model.is_dir()
        or not model.is_relative_to(RT)
    ):
        raise ValueError("expected the staged B12 step-00020/hf directory")
    manifest = _regular(parent / "COMMITTED.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != PARENT_PIN:
        raise ValueError("unrecognized B12 checkpoint")
    doc = json.loads(manifest)
    assert (doc["run"], doc["step"], doc["cursor"], doc["world"]) == (PARENT, 20, 960, 12)
    assert doc["signature"] == PARENT_SIG and doc["policy_checksum"] == PARENT_POLICY
    assert len(doc["files"]) == 54
    for f in ["VERIFIED"] + [f"verified-{i:02d}" for i in range(12)]:
        assert _regular(parent / f).read_bytes() == b"yes"
    entries = {k: v for k, v in doc["files"].items() if k.startswith("hf/")}
    if {"hf/" + p.name for p in model.iterdir()} != set(entries) or "hf/config.json" not in entries:
        raise ValueError("unexpected processor inventory")
    assets = []
    for name, (size, digest) in sorted(entries.items()):
        p = _regular(parent / name)
        if p.stat().st_size != size:
            raise ValueError(("wrong checkpoint file size", name))
        if p.suffix == ".safetensors":
            continue
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(("processor asset checksum mismatch", name))
        assets.append([name, digest])
    return _digest(assets)


def _args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--node", type=int, choices=(0, 1, 2, 3), required=True)
    parser.add_argument("--urls", nargs=2, required=True)
    parser.add_argument("--cursor", type=int, required=True)
    parser.add_argument("--policy", type=int, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    if args.policy == 20 and not args.preflight:
        raise ValueError("the signed first batch must come from the archived samples")
    if args.urls != [endpoint(p) for p in ports()]:
        raise ValueError("unexpected TP4 endpoint order")
    if not (20 <= args.policy < 1000 and args.cursor == 960 + (args.policy - 20) * 256):
        raise ValueError("A14 cursor does not match the immediately preceding policy")
    if len(set(args.urls)) != 2 or any(
        not re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}", url) or int(url.rsplit(":", 1)[1]) > 65535
        for url in args.urls
    ):
        raise ValueError("two distinct loopback HTTP ports are required")
    folder = args.folder
    if (
        folder.resolve() != folder
        or not folder.is_relative_to(RT)
        or folder.name != f"step-{args.policy + 1:05d}"
        or folder.parent.name != "meanflow_batch"
    ):
        raise ValueError("A14 requires an absolute local meanflow_batch/step-XXXXX folder")
    return args


def _native():
    global component, semantic, cursor_after
    # meanflow_io validates the complete staged source manifest on import.
    import meanflow_io

    source = source_record()
    assert meanflow_io.C == ROOT and source["sha256"]["meanflow_collect_v76.py"] == sha(__file__)
    import meanflow_component as component
    import meanflow_core_v10 as core
    import meanflow_judge_v76 as semantic
    import meanflow_trace_v76 as trace
    import meanflow_slots_v76 as slots
    from meanflow_markup63 import guard
    from meanflow_stream_v35 import stream_generate_once
    from meanflow_boundary_v35 import check_end
    from meanflow_replay_v76 import A14_RUN, B12_RUN, cursor_after, SHAPE, SAMPLING

    assert RUN == A14_RUN and PARENT == B12_RUN
    assert SHAPE == dict(
        num_prompts=256, group_size=5, response_count=1280, accumulation_steps=160, seed_mode="base6_first5"
    )
    assert SAMPLING == dict(temperature=1.0, top_p=0.95, kl_coef=0.0, start_cursor=960)
    assert semantic.graph.reward.VERSION == "V1" and semantic.scoring.VERSION == "V3.1"
    assert not core.torch.cuda.is_initialized() and trace.LIMIT == 98304 and trace.VOCAB == 248320
    core.detect_stage2_ir_loop = guard
    core.rollout_one = semantic.generate
    core.meanflow_distill_critic_fn = semantic.judge
    core.stream_generate_once = stream_generate_once
    assert slots.rollout is trace.rollout and slots.prompt_info is trace.prompt_info
    return core, trace, slots, check_end, source


def _load(args):
    processor_sha = _processor_assets(args.model)
    assert processor_sha == pin("processor")
    core, trace, slots, check_end, source = _native()
    random.seed(42)
    core.torch.manual_seed(42)
    proc = core.AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    eid = proc.tokenizer.encode("</think>", add_special_tokens=False)[-1]
    check_end(proc.tokenizer, eid)
    assert (
        LR == 1e-6
        and THINKING == component.costs.reference.THOUGHT_WEIGHT
        and PROFILE in component.costs.reference.CREDIT
    )
    pool, dataset, images, paths = load_data()
    assert (
        dataset == EXPECTED_TRAIN and images == EXPECTED_IMAGES and args.cursor == cursor_after(args.policy)
    )
    rows = pool[args.cursor : args.cursor + 256]
    ids = [r["episode_id"] for r in rows]
    assert len(rows) == len(set(ids)) == 256 and all(paths[r["episode_id"]] == r["image_path"] for r in rows)
    assert not core.torch.cuda.is_initialized()
    first = args.node * 64
    receipt = dict(
        run=RUN,
        node=args.node,
        step=args.policy + 1,
        policy=args.policy,
        cursor=args.cursor,
        weight_version=f"{RUN}-{args.policy}",
        code=source["code"],
        release=source["release"],
        dataset_sha=dataset,
        image_sha=images,
        ids_sha=_digest(ids),
        half_ids_sha=_digest(ids[first : first + 64]),
        processor_sha=processor_sha,
        source_manifest_sha=PARENT_PIN,
        num_prompts=256,
        group_size=5,
    )
    return core, trace, slots, proc, eid, rows, receipt


def _preflight(core, trace, proc, rows, receipt):
    stamps = []
    for r in rows:
        image, canvas, prompt, raw, q = trace.prompt_info(core, proc, r)
        assert sha(image) == r["sha256"] and 0 < len(raw) <= q < trace.LIMIT
        gold, size, digest = semantic.target(r["episode_id"], r["gold_sha"], *canvas)
        assert digest == r["gold_sha"] and len(gold.nodes) > 0 and tuple(size) == tuple(canvas)
        stamps.append([r["episode_id"], digest, raw, q])
    return dict(
        receipt,
        count=len(stamps),
        inputs_sha=_digest(stamps),
        min_prompt=min(s[-1] for s in stamps),
        max_prompt=max(s[-1] for s in stamps),
    )


def _absent(fd, name):
    try:
        os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise FileExistsError("refusing to replace " + name)


@contextmanager
def _exclusive(folder, node):
    # Each node owns its local directory. Directory locking covers the entire
    # generation interval, not just the final two renames.
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        st = os.fstat(fd)
        if (
            folder.resolve(strict=True) != folder
            or not os.path.samestat(st, folder.stat())
            or st.st_uid != os.geteuid()
            or stat.S_IMODE(st.st_mode) != 0o700
        ):
            raise PermissionError("private output directory (0700) required")
        for suffix in (".pkl", ".json", ".pkl.tmp", ".json.tmp"):
            _absent(fd, f"half-{node}" + suffix)
        yield fd
    finally:
        os.close(fd)


class _Hashed:
    """Hash contiguous protocol-5 buffers in place, with bounded write sizes."""

    def __init__(self, file):
        self.file = file
        self.sha = hashlib.sha256()
        self.size = 0

    def write(self, buf):
        view = memoryview(buf).cast("B")
        for offset in range(0, len(view), 16 << 20):
            part = view[offset : offset + (16 << 20)]
            if self.file.write(part) != len(part):
                raise IOError("short A14 write")
            self.sha.update(part)
        self.size += len(view)
        return len(view)


def _publish(fd, name, emit):
    tmp = name + ".tmp"
    _absent(fd, name)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(tmp, flags, 0o600, dir_fd=fd), "wb") as f:
        stream = _Hashed(f)
        emit(stream)
        f.flush()
        os.fsync(f.fileno())
        st = os.fstat(f.fileno())
        assert (
            stat.S_ISREG(st.st_mode)
            and stat.S_IMODE(st.st_mode) == 0o600
            and st.st_uid == os.geteuid()
            and st.st_nlink == 1
            and st.st_size == stream.size > 0
        )
        assert os.path.samestat(st, os.stat(tmp, dir_fd=fd, follow_symlinks=False))
        _absent(fd, name)
        os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
        assert os.path.samestat(st, os.stat(name, dir_fd=fd, follow_symlinks=False))
    return stream.sha.hexdigest(), stream.size


def _collect(args, fd):
    core, trace, slots, proc, eid, rows, receipt = _load(args)
    _report("A14_COLLECT_READY", receipt)
    started = time.monotonic()
    records = slots.sample_half(
        core, proc, eid, rows, args.cursor, receipt["weight_version"], args.urls, args.node, concurrency=96
    )
    elapsed = time.monotonic() - started
    assert len(records) == 320 and math.isfinite(elapsed) and elapsed > 0
    tokens = actions = 0
    for i, r in enumerate(records, args.node * 320):
        g, j = divmod(i, 5)
        slots._identity(r, rows, args.cursor, receipt["weight_version"], g, j)
        if j == 0:
            assert sha(r["image_path"]) == rows[g]["sha256"]
        else:
            assert r["image_path"] == records[i - args.node * 320 - j]["image_path"]
        n = r["completion_tokens"]
        assert (
            0 < n
            and n + r["forced_n"] == len(r["ids"]) == len(r["mu"]) == len(r["lengths"])
            and r["prompt_tokens"] + len(r["ids"]) <= trace.LIMIT
        )
        tokens += n
        actions += len(r["ids"])
    assert not core.torch.cuda.is_initialized()
    name = f"half-{args.node}"
    digest, size = _publish(fd, name + ".pkl", lambda f: pickle.dump(records, f, protocol=5))
    receipt.update(
        count=len(records),
        sha256=digest,
        bytes=size,
        elapsed=elapsed,
        tokens=tokens,
        actions=actions,
        forced=actions - tokens,
        tokens_per_s=tokens / elapsed,
        protocol=5,
    )
    _publish(fd, name + ".json", lambda f: f.write(_json(receipt)))
    return receipt


def main(argv=None):
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("run with assertions enabled and CUDA_VISIBLE_DEVICES empty")
    if os.environ.get("MEANFLOW_RUN", RUN) != RUN or "MEANFLOW_LEGACY" in os.environ:
        raise RuntimeError("wrong collector run")
    os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    args = _args(argv)
    if args.preflight:
        core, trace, slots, proc, eid, rows, receipt = _load(args)
        out = _preflight(core, trace, proc, rows, receipt)
        _report("A14_PREFLIGHT_PASS", out)
        return out
    with _exclusive(args.folder, args.node) as fd:
        out = _collect(args, fd)
    _report("A14_COLLECT_PASS", out)
    return out


if __name__ == "__main__":
    main()
