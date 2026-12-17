"""Build the local A14 handoff from verified evidence. No cluster credentials required."""

from __future__ import annotations

import argparse
import json
import hashlib
import os
from pathlib import Path
from meanflow_runtime import (
    ROOT,
    atomic_json,
    checked_root,
    config_env,
    digest,
    directory,
    load_config,
    pin,
    ports,
    resident_digest,
    run_name,
    source_record,
    train,
    workers,
)


def read_manifest(path, expected):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Expected a local, non-symlink file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Manifest digest mismatch")
    return json.loads(raw)


def environment():
    hub = checked_root() / "meanflow_cache" / "hub"
    return dict(
        config_env(),
        MEANFLOW_RUN=run_name(),
        MEANFLOW_PROFILE="v31_c6",
        MEANFLOW_PORT=str(ports()[0]),
        MEANFLOW_LR="1e-6",
        MEANFLOW_OBJECT="0.6",
        MEANFLOW_LOGS=str(directory("logs_root")),
        MEANFLOW_RESUME=str(directory("resume")),
        MEANFLOW_OVERLAP="0",
        MEANFLOW_LOSS="token",
        MEANFLOW_END="1000",
        WORLD_SIZE="32",
        HF_HOME=str(hub.parent),
        HF_HUB_CACHE=str(hub),
        HUGGINGFACE_HUB_CACHE=str(hub),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )


def build():
    from meanflow_motor_v76 import GATE, verify_first
    from meanflow_pdd_score import details
    from meanflow_replay_v76 import SHAPE, SAMPLING
    from meanflow_component import PROFILES, costs
    from rl import critic, graph_critic

    old = read_manifest(directory("parent_logs") / "handoff.json", pin("parent_hand"))
    gate = read_manifest(GATE, pin("gate"))
    profile = "v31_c6"
    name = run_name()
    assert len({name, run_name("parent"), run_name("original")}) == 3
    assert old["destination"] == run_name("parent") and old["profile"] == profile
    assert gate["run"] == name and gate["step"] == 20 and gate["start_policy"] == pin("parent_policy")
    assert gate["transport"] == resident_digest() == pin("resident")
    assert gate["workers"] == workers() and gate["version"] == name + "-20"
    assert len(gate["guards"]) == len(gate["lanes"]) == 4
    assert verify_first(gate["first"]["halves"])
    record = source_record()
    code = record["modules"]
    previous = old["modules"]
    partitions = {str(i): pin(f"partition_{i}") for i in range(4)}
    assert len(set(partitions.values())) == 4
    changes = sorted(k for k in previous.keys() | code.keys() if previous.get(k) != code.get(k))
    pending = train()["pending_header"]
    assert set(pending) == {
        "actions",
        "behavior",
        "cursor",
        "order",
        "run",
        "sha",
        "signature",
        "size",
        "step",
        "tokens",
    }
    assert pending["run"] == run_name("parent") and pending["step"] == 21 and pending["cursor"] == 960
    assert hashlib.sha256(json.dumps(pending, sort_keys=True, allow_nan=False).encode()).hexdigest() == pin(
        "parent_queue"
    )
    score = load_config()["score"]
    engine = dict(
        world=32,
        dp=8,
        ep=4,
        engines=8,
        layout="tp4",
        capacity=248320,
        resident_engines=True,
        weight_transport="cpu_staged_nccl",
        overlap=False,
        total_concurrency=768,
        port=ports()[0],
        ports=list(ports()),
        memory_patch=pin("resident"),
        gate_sha256=pin("gate"),
        guards=gate["guards"],
        lanes=gate["lanes"],
    )
    return dict(
        **SHAPE,
        **SAMPLING,
        **details(profile),
        mode="restore",
        step=20,
        source=run_name("parent"),
        destination=name,
        profile=profile,
        source_release=pin("parent_release"),
        source_signature=pin("parent_signature"),
        source_manifest_sha=pin("parent_manifest"),
        model=pin("baseline"),
        start_policy=pin("parent_policy"),
        previous_checksum=pin("parent_policy"),
        data=score["train_sha256"],
        eval=score["fixed_sha256"],
        images=pin("images"),
        modules=code,
        public_source=record["code"],
        actor_code=code["meanflow_train_v76.py"],
        judge=code["meanflow_judge_v76.py"],
        critic=digest(Path(critic.__file__)),
        graph=digest(Path(graph_critic.__file__)),
        resume_delta=changes,
        partition_sha=partitions,
        replay={},
        discarded_pending={"21": pending},
        weight_version=name + "-20",
        workers=workers(),
        execution_nodes=workers(),
        engine_build=engine,
        old_engine_clients=0,
        concurrency=96,
        context=139264,
        output_format="xml",
        gold_format="native_xml_5344",
        credit_config=list(PROFILES[profile]),
        lr=1e-6,
        lr_schedule=costs.reference.rates(profile, 1e-6),
        thought_scale=0.2,
        object_strength=0.6,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("handoff", "check", "start"))
    parser.add_argument("--node", type=int, choices=range(4))
    args = parser.parse_args()
    if (args.command == "handoff") != (args.node is None):
        parser.error("use --node for check and start only")
    os.umask(0o077)
    os.environ.update(environment())
    hand = build()
    import meanflow_train_v76 as learner

    learner.scoring.validate(hand, learner.PROFILE)
    learner.authenticate_parent(hand, directory("resume"))
    folder = directory("logs_root") / run_name()
    meta = folder / "handoff.json"
    if args.command == "handoff":
        print("MEANFLOW_HANDOFF_SHA", atomic_json(meta, hand))
        return
    assert read_manifest(meta, os.environ["MEANFLOW_HANDOFF_SHA"]) == hand
    guard = hand["engine_build"]["guards"][args.node]
    exe = str(directory("actor_python"))
    argv = [
        exe,
        "-B",
        "-u",
        str(ROOT / "meanflow_rank_v76.py"),
        args.command,
        "n" + str(args.node),
        "meanflow_train_v76.py",
        hand["actor_code"],
        str(folder),
        str(guard["watch"]),
        str(guard["hold"]),
        os.environ["MASTER_PORT"],
    ]
    os.execve(exe, argv, os.environ.copy())


if __name__ == "__main__":
    main()
