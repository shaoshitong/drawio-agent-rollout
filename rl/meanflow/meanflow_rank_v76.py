"""Sibling rank launcher for a pre-validated node. Never sends process signals."""

import os, sys, subprocess, socket, hashlib, json
from pathlib import Path
from meanflow_runtime import (
    checked_root,
    directory,
    config_env,
    run_name,
    workers,
    ports,
    command_digest,
    pin,
    source_record,
)


def write(f, data):
    tmp = f.with_suffix(f.suffix + ".tmp")
    assert not f.exists()
    with tmp.open("x") as h:
        json.dump(data, h)
        h.flush()
        os.fsync(h.fileno())
    os.replace(tmp, f)


def main():
    os.umask(0o077)
    root = Path(__file__).parent.resolve()
    assert len(sys.argv) == 9
    mode, node, code, sha, logdir, watch, sleeppid, port = sys.argv[1:]
    assert mode in ("check", "start") and node in ("n0", "n1", "n2", "n3")
    rank = 8 * int(node[1])
    assert code == "meanflow_train_v76.py"
    assert port == os.environ["MASTER_PORT"] and os.environ["WORLD_SIZE"] == "32"
    assert (
        int(watch) > 1 and int(sleeppid) > 1 and watch == str(int(watch)) and sleeppid == str(int(sleeppid))
    )
    from meanflow_query_v11 import verify_backend

    verify_backend()
    assert command_digest(watch) == pin("watch_command") and command_digest(sleeppid) == pin("hold_command")
    assert (root / code).is_file() and hashlib.sha256((root / code).read_bytes()).hexdigest() == sha
    runtime = checked_root()
    exe = directory("actor_python")
    assert exe.is_file() and os.access(exe, os.X_OK)
    folder = Path(logdir)
    allowed = Path(os.environ["MEANFLOW_LOGS"]) / os.environ["MEANFLOW_RUN"]
    assert folder == allowed == directory("logs_root") / run_name() and folder.resolve() == folder
    assert os.environ["MEANFLOW_LOSS"] == "token" and "MEANFLOW_LEGACY" not in os.environ
    assert folder.is_dir() and not (folder / "meanflow_go").exists()
    assert (folder / "handoff.json").is_file() and os.environ["MEANFLOW_HANDOFF_SHA"] == hashlib.sha256(
        (folder / "handoff.json").read_bytes()
    ).hexdigest()
    hand = json.loads((folder / "handoff.json").read_bytes())
    assert float(os.environ["MEANFLOW_LR"]) == hand["lr"] and hand["lr"] == 1.0e-6
    assert (
        hand["destination"] == os.environ["MEANFLOW_RUN"]
        and hand["profile"] == os.environ["MEANFLOW_PROFILE"]
    )
    assert hand["actor_code"] == sha and hand["reward_version"] == "V3.1" and hand["profile"] == "v31_c6"
    assert hand["workers"][int(node[1])] == socket.gethostname()
    assert hand["modules"] == source_record()["modules"]
    from meanflow_component import PROFILES, costs

    assert hand["lr_schedule"] == costs.reference.rates(hand["profile"], hand["lr"])
    assert os.environ["MEANFLOW_RUN"] == run_name()
    assert float(os.environ["MEANFLOW_OBJECT"]) == PROFILES[os.environ["MEANFLOW_PROFILE"]][0]
    assert all(
        os.environ.get(k) == str(runtime / "meanflow_cache" / "hub")
        for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")
    )
    all_ids = [int(k) for k in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
    assert all_ids == list(range(8)) and rank in (0, 8, 16, 24)
    assert os.environ["MEANFLOW_OVERLAP"] == "0" and os.environ["MEANFLOW_PORT"] == str(ports()[0])
    assert hand["concurrency"] == 96 and hand["num_prompts"] == 256 and hand["group_size"] == 5
    assert hand["response_count"] == 1280 and hand["accumulation_steps"] == 160
    assert hand["destination"] == run_name() and hand["workers"] == workers()
    assert set(hand["partition_sha"]) == {"0", "1", "2", "3"}
    resume = Path(os.environ["MEANFLOW_RESUME"])
    assert resume == directory("resume") and resume.resolve() == resume and resume.is_relative_to(runtime)
    split = resume.parent / "meanflow_split" / "PARTITION.json"
    assert split.resolve() == split and split.is_file()
    assert hashlib.sha256(split.read_bytes()).hexdigest() == hand["partition_sha"][node[1]]
    mem = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
    )
    available = [int(x) for x in mem.splitlines()]
    assert len(available) == 8 and min(available[i] for i in all_ids) > 110000, available
    import meanflow_motor_v76 as mm

    cfg = hand["engine_build"]
    assert cfg["resident_engines"] and cfg["weight_transport"] == "cpu_staged_nccl"
    ii = rank // 8
    assert int(watch) == cfg["guards"][ii]["watch"] and int(sleeppid) == cfg["guards"][ii]["hold"]
    assert mm.admit(cfg, ii)
    assert str(os.getpid()) not in (sleeppid, watch)
    for p in Path("/proc").glob("[1-9]*/cmdline"):
        try:
            v = p.read_bytes().rstrip(b"\0").split(b"\0")
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
        if (
            len(v) > 1
            and not any(x.endswith(b"meanflow_rank_v76.py") for x in v)
            and v[0].rsplit(b"/", 1)[-1].startswith(b"python")
        ):
            assert (
                not any(
                    x.rsplit(b"/", 1)[-1].startswith(
                        (b"meanflow_distill_actor_", b"meanflow_train_", b"meanflow_distill_host_")
                    )
                    for x in v[1:]
                    if x.endswith(b".py")
                )
                or int(p.parent.name) == os.getpid()
            ), p
    if rank == 0:
        with socket.socket() as s:
            s.bind((os.environ["MASTER_ADDR"], int(port)))
    targets = [(local, rank + local, folder / f"rank-{rank + local}.log") for local in range(len(all_ids))]
    assert [r for _, r, _ in targets] == list(range(rank, rank + 8))
    assert all(not os.path.lexists(f) for local, r, f in targets)
    assert not (folder / f"launch-{node}.json").exists()
    assert not (folder / f"status-{node}.json").exists()
    print("RANK_DRY_RUN", node, all_ids, [r for l, r, f in targets], sha, flush=True)
    if mode == "check":
        return
    children = {}
    for local, r, f in targets:
        env = dict(os.environ, RANK=str(r), LOCAL_RANK=str(local))
        env.update(config_env())
        with f.open("xb") as log:
            child = subprocess.Popen(
                [str(exe), "-B", "-u", str(root / code), "run"],
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        children[r] = child
    write(
        folder / f"launch-{node}.json",
        dict(pids={str(k): v.pid for k, v in children.items()}, node=node, code=code, sha=sha, port=port),
    )
    print("STARTED", node, [(k, v.pid) for k, v in children.items()], flush=True)
    ended = {str(k): v.wait() for k, v in children.items()}
    write(folder / f"status-{node}.json", dict(returns=ended, node=node, code=code, sha=sha, port=port))
    print("EXIT_CODES", ended, flush=True)
    if any(ended.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
