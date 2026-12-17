"""V3.1 offline compiler settings, source verification and atomic persistence."""

import os, json, hashlib, tempfile, sys
from pathlib import Path
from functools import lru_cache

from meanflow_score_config import checked_root, load_config, path_of, verify_source

C = Path(__file__).resolve().parent
RT = checked_root()
SCRATCH = RT / "meanflow_score"
SETTINGS = load_config()["score"]
CACHE = SCRATCH / "meanflow_layers"
CPU_PYTHON = path_of(SETTINGS.get("python", sys.executable))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(path)
    if isinstance(data, str):
        data = data.encode()
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="meanflow_", suffix=".tmp", delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@lru_cache(maxsize=1)
def verified():
    return verify_source()["code"]


verified()
