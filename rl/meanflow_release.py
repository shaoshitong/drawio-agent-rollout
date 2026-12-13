"""A reward release is independent of the policy checkpoint and training run."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

if __package__:
    from . import graph_critic
else:
    import graph_critic

from drawio import compiler


@lru_cache(maxsize=1)
def _modules():
    here = Path(graph_critic.__file__).resolve().parent
    names = (
        "graph_critic.py",
        "critic.py",
        "meanflow_judge.py",
        "meanflow_reward.py",
        "meanflow_release.py",
        "gdpo.py",
        "workflow.py",
        "train.py",
    )
    files = [here / name for name in names]
    files.extend(Path(compiler.__file__).parent.glob("*.py"))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def manifest(version="V1"):
    if version not in ("V0", "V1"):
        raise ValueError(f"Unknown reward version: {version}")
    record = {"reward_version": version, "compiler": compiler.COMPILER_VERSION, "modules": _modules().copy()}
    raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return dict(record, reward_signature=hashlib.sha256(raw).hexdigest())


@lru_cache(maxsize=2)
def signature(version="V1"):
    return manifest(version)["reward_signature"]


def verify(version, expected):
    current = signature(version)
    if expected != current:
        raise ValueError(f"Reward release mismatch for {version}: {expected!r} != {current!r}")
    return current


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2, sort_keys=True))
