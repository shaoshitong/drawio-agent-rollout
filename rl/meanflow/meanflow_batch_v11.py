from pathlib import Path
import os, json
from meanflow_runtime import endpoint, ports

URL = endpoint(ports()[0])


def write_json(path, obj):
    p = Path(path)
    assert not p.exists(), str(p)
    t = p.with_suffix(p.suffix + ".tmp")
    with t.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(t, p)
