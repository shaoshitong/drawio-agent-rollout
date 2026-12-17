"""Machine-local configuration. No site defaults or secrets belong in this tree."""

from __future__ import annotations

import hashlib
import random
import json
import os
from pathlib import Path
import re
import tempfile

from meanflow_score_config import (
    checked_root,
    config_path,
    digest,
    load_config,
    path_of,
    verify_source,
)

if not __debug__:
    raise RuntimeError("The training and checkpoint checks require Python assertions")

ROOT = Path(__file__).resolve().parent
HEX = re.compile(r"[0-9a-f]{64}")


def train():
    return load_config()["train"]


def score_path(key):
    return path_of(load_config()["score"][key])


def directory(key):
    return path_of(train()[key])


def pin(name):
    value = train()["pins"][name]
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise ValueError(("Invalid SHA-256", name))
    return value


def run_name(key="run"):
    value = train()[key]
    if not re.fullmatch(r"meanflow_[a-z0-9_]+", value):
        raise ValueError(("Invalid run name", key))
    return value


def ports():
    values = train()["ports"]
    assert isinstance(values, list) and len(values) == 2
    assert all(type(v) is int and 1024 <= v < 65536 for v in values) and len(set(values)) == 2
    return tuple(values)


def endpoint(port):
    assert port in ports()
    return f"http://127.0.0.1:{port}"


def workers():
    names = train()["workers"]
    assert len(names) == 4 and len(set(names)) == 4
    assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", v) for v in names)
    return names


def source_record():
    # Keep one manifest for the scorer, the learner and the sampled actions.
    actual = verify_source()
    modules = actual["modules"]["score"]
    return {
        "role": "learner",
        "modules": modules,
        "sha256": modules,
        "code": actual["code"],
        "release": hashlib.sha256(json.dumps(modules, sort_keys=True).encode()).hexdigest(),
    }


def resident_digest():
    base = ROOT / "meanflow_resident"
    table = {}
    for name in ("meanflow_boot.py", "meanflow_patch.py"):
        f = base / name
        assert f.resolve(strict=True) == f
        table[name] = digest(f)
    return hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()


def command_digest(pid):
    return digest(Path("/proc", str(pid), "cmdline"))


def config_env():
    return {"MEANFLOW_CONFIG": str(config_path()), "PYTHONPATH": str(ROOT.parents[1])}


def atomic_json(path, payload):
    """Write one new artifact. Refuse to repurpose an existing run or a symlink."""
    path = Path(path)
    if path.resolve() != path or path.is_relative_to(ROOT):
        raise ValueError("Choose an output outside the source tree, without links")
    data = (json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    if os.path.lexists(path):
        if path.is_file() and path.read_bytes() == data:
            return digest(path)
        raise FileExistsError(path.name)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix="meanflow_", suffix=".tmp", delete=False
    ) as h:
        h.write(data)
        h.flush()
        os.fsync(h.fileno())
    if path.resolve() != path or os.path.lexists(path):
        raise FileExistsError(path.name)
    os.replace(h.name, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return digest(path)


def episode(row):
    v = row["episode_id"]
    if not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", v):
        raise ValueError("Invalid episode identifier")
    return v


def supervised_rows():
    root = score_path("pairs_root")
    assert root.resolve(strict=True) == root and root.is_dir()
    data = root / "meanflow_pairs.jsonl"
    assert data.resolve(strict=True) == data
    raw = data.read_bytes()
    if hashlib.sha256(raw).hexdigest() != load_config()["score"]["train_sha256"]:
        raise ValueError("Unexpected training pairs")
    rows = [json.loads(x) for x in raw.splitlines() if x.strip()]
    assert len(rows) == len({episode(r) for r in rows}) == 5344
    origins = set()
    for r in rows:
        relative = Path(episode(r)) / "image.png"
        image = root / relative
        assert image.resolve(strict=True) == image and image.is_file()
        if "image_path" in r:
            # The archived manifest is pinned byte-for-byte. Its former mount
            # point is metadata only. Never open a path supplied by a row.
            p = Path(r["image_path"])
            assert ".." not in p.parts and p.parts[-2:] == relative.parts
            assert p.is_absolute() or p == relative
            origins.add(p.parent.parent)
        r["image_path"] = str(image)
        assert HEX.fullmatch(r["gold_sha"]) and HEX.fullmatch(r["sha256"])
    assert len(origins) <= 1
    return rows


def prompt_sequence(rows):
    assert len(rows) == 5344 and len({r["episode_id"] for r in rows}) == 5344
    rng = random.Random(42)
    pool = []
    original = []
    swaps = []
    while len(pool) < 960 + 256 * 980:
        order = rows.copy()
        rng.shuffle(order)
        if len(original) < 48000:
            original.extend(order)
        offset = len(pool)
        if offset:
            n = (offset - 960) % 256
            if n:
                previous = {r["episode_id"] for r in pool[-n:]}
                j = 256 - n
                for i in range(256 - n):
                    if order[i]["episode_id"] in previous:
                        while order[j]["episode_id"] in previous:
                            j += 1
                        swaps.append((offset + i, offset + j))
                        order[i], order[j] = order[j], order[i]
                        j += 1
        pool.extend(order)
    pool = pool[: 960 + 256 * 980]
    original = original[:48000]
    assert len(pool) == 251840 and original[:5344] == pool[:5344]
    assert all(
        len(set(r["episode_id"] for r in pool[i : i + 256])) == 256 for i in range(960, len(pool), 256)
    )
    assert all(len(set(r["episode_id"] for r in original[i : i + 48])) == 48 for i in range(0, 48000, 48))
    return pool, original, swaps


def prepare_lengths():
    """Tokenize the editable references in the same order as the first epoch."""
    from meanflow_pdd_measure import measure
    from transformers import AutoProcessor

    root = score_path("pairs_root")
    source = directory("resume")
    if digest(source / "COMMITTED.json") != pin("parent_manifest"):
        raise ValueError("Untrusted source checkpoint")
    from meanflow_collect_v76 import _processor_assets

    if _processor_assets(source / "hf") != pin("processor"):
        raise ValueError("Untrusted processor inventory")
    tokenizer = AutoProcessor.from_pretrained(
        source / "hf", local_files_only=True, trust_remote_code=True
    ).tokenizer
    rows = supervised_rows()
    pool, _, _ = prompt_sequence(rows)
    refs = []
    for row in pool[: len(rows)]:
        path = root / episode(row) / "meanflow.xml"
        assert path.resolve() == path and digest(Path(row["image_path"])) == row["sha256"]
        count = measure(tokenizer, path.read_bytes(), row)[0]
        refs.append((episode(row), row["gold_sha"], count))
    table_sha = hashlib.sha256(json.dumps(refs, separators=(",", ":")).encode()).hexdigest()
    data = {
        "lengths": [x[2] for x in refs],
        "table_sha": table_sha,
        "measurement_sha": digest(ROOT / "meanflow_pdd_measure.py"),
        "train_sha256": load_config()["score"]["train_sha256"],
    }
    return atomic_json(checked_root() / "meanflow_lengths.json", data)


def load_data():
    from meanflow_judge_v76 import convert_row
    from meanflow_pdd_reference import bind, THOUGHT_WEIGHT
    from meanflow_replay_v76 import cursor_after

    rows = supervised_rows()
    root = score_path("pairs_root")
    assert json.loads((root / "meanflow_proof.json").read_bytes())["sha256"] == pin("pair_archive")
    pool, oldpool, swaps = prompt_sequence(rows)
    assert hashlib.sha256("".join(r["sha256"] for r in oldpool).encode()).hexdigest() == pin("parent_images")
    assert len(swaps) == 101 and len(pool) == cursor_after(1000) and pool[:960] == oldpool[:960]
    table = {episode(r): convert_row(r) for r in rows}
    pool = [table[episode(r)].copy() for r in pool]
    images = hashlib.sha256("".join(r["sha256"] for r in pool).encode()).hexdigest()
    assert images == pin("images") and THOUGHT_WEIGHT == 0.2
    bind(pool)
    return pool, load_config()["score"]["train_sha256"], images, {episode(r): r["image_path"] for r in rows}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("lengths", "verify"))
    cmd = parser.parse_args().command
    source_record()
    if cmd == "lengths":
        print("train.lengths_sha256", prepare_lengths())
    else:
        assert len({run_name(k) for k in ("run", "parent", "original")}) == 3
        assert len(workers()) == 4 and len(ports()) == 2
        assert digest(score_path("fixed_file")) == load_config()["score"]["fixed_sha256"]
        rows, _, _, paths = load_data()
        print("Verified", len(paths), "pairs and", len(rows), "ordered prompts")
