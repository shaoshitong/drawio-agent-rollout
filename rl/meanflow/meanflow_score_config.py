"""Local settings and byte-level integrity checks for the offline scorer."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent


def config_path() -> Path:
    name = os.environ.get("MEANFLOW_CONFIG")
    if not name:
        raise ValueError("Set MEANFLOW_CONFIG to a local JSON settings file")
    return Path(name).expanduser().resolve(strict=True)


def path_of(value) -> Path:
    """Interpret relative names beside the settings file, preserving virtualenv links."""
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("Expected a nonempty file or directory name")
    p = Path(value).expanduser()
    return p if p.is_absolute() else Path(os.path.abspath(config_path().parent / p))


@lru_cache(maxsize=1)
def _read(path):
    cfg = json.loads(path.read_bytes())
    if not isinstance(cfg, dict):
        raise TypeError("Settings must be a JSON object")
    return cfg


def load_config() -> dict:
    return _read(config_path())


def checked_root():
    root = path_of(load_config()["runtime"])
    if root.resolve() != root or root.is_relative_to(HERE):
        raise ValueError("Use a separate runtime directory without symlinks")
    return root


def score_paths():
    cfg = load_config()["score"]
    root = checked_root()
    return (
        root / "meanflow_score_source.json",
        path_of(cfg.get("browser_manifest", root / "meanflow_browser.json")),
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _json(data):
    return (json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _hashes(root, files):
    out = {}
    for path in files:
        if not path.is_file() or path.resolve() != path:
            raise ValueError("Expected a regular file without symlinks")
        out[path.relative_to(root).as_posix()] = digest(path)
    return out


def repo_root() -> Path:
    import rl
    import drawio

    root = Path(rl.__file__).resolve().parent.parent
    if Path(drawio.__file__).resolve().parent != root / "drawio":
        raise ValueError("Use the compiler from the same repository as the critic")
    return root


def source_manifest():
    """Bind the actor-side adapters and the public compiler imported by the worker."""
    if not __debug__:
        raise RuntimeError("Run the scorer with Python assertions enabled")
    root = repo_root()
    package = root / "drawio"
    local = _hashes(HERE, HERE.glob("meanflow_*.py"))
    required = {
        "meanflow_score.py",
        "meanflow_adapter.py",
        "meanflow_paper.py",
        "meanflow_d5_cpu.py",
        "meanflow_d5_online.py",
        "meanflow_d5_gold.py",
        "meanflow_layers.py",
        "meanflow_score_config.py",
        "meanflow_io.py",
        "meanflow_graph_critic.py",
        "meanflow_markup63.py",
        "meanflow_pdd_input.py",
        "meanflow_component.py",
    }
    if not required <= local.keys():
        raise ValueError(("Missing scoring dependencies", sorted(required - local.keys())))
    files = [package / "__init__.py"]
    for folder in ("compiler", "compare", "runtime", "utils"):
        files.extend((package / folder).glob("*.py"))
    files.append(package / "runtime" / "native.js")
    deps = _hashes(package, files)
    required = {
        "compiler/compiler.py",
        "compiler/meanflow_crop.py",
        "compare/meanflow_picture.py",
        "runtime/editor.py",
        "runtime/official.py",
    }
    if not required <= deps.keys():
        raise ValueError(("Incomplete compiler installation", sorted(required - deps.keys())))
    if deps["runtime/native.js"] != "649f4995daf80e3a633af7fe7b2a95303ee4ba0dc4a3deec67805bf5adb40d1a":
        raise ValueError("Unexpected native renderer")
    originals = ("__init__.py", "graph_critic.py", "critic.py", "meanflow_release.py", "meanflow_reward.py")
    critic = _hashes(root / "rl", [root / "rl" / file for file in originals])
    modules = {"score": local, "drawio": deps, "rl": critic}
    return dict(version="V3.1", modules=modules, code=hashlib.sha256(_json(modules)).hexdigest())


def browser_manifest():
    cfg = load_config()["score"]
    chrome = path_of(cfg["chrome"])
    war = path_of(cfg["war"])
    if not chrome.is_file() or not os.access(chrome, os.X_OK):
        raise ValueError("Missing browser executable")
    if war.resolve() != war:
        raise ValueError("Use the physical editor archive path")
    # The public runtime pins this version and opens assets relative to its archive.
    from drawio.runtime.editor import WAR_SHA

    archive = digest(war)
    if archive != WAR_SHA:
        raise ValueError("Editor archive does not match the compiler runtime")
    base = war.parent
    files = [f for name in ("lib", "fonts") for f in (base / name).rglob("*") if f.is_file()]
    if (base / "fonts.conf").exists():
        files.append(base / "fonts.conf")
    return dict(exe=digest(chrome), war=archive, assets=_hashes(base, files))


def _verify(path, pin, build):
    if path.is_symlink() or digest(path) != pin:
        raise ValueError("Local scoring manifest checksum mismatch")
    actual = build()
    if hashlib.sha256(_json(actual)).hexdigest() != pin:
        raise ValueError("Local scoring dependency changed")
    return actual


def verify_source():
    return _verify(score_paths()[0], load_config()["score"]["source_sha256"], source_manifest)


@lru_cache(maxsize=1)
def verify_assets():
    return _verify(score_paths()[1], load_config()["score"]["browser_sha256"], browser_manifest)


def _publish(path, data):
    if path.resolve() != path or path.is_relative_to(HERE):
        raise ValueError("Use a separate manifest directory without symlinks")
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError("Use a new runtime directory for a different manifest")
        return
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="meanflow_", suffix=".tmp", dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    if path.read_bytes() != data:
        raise OSError("Manifest readback failed")


def prepare():
    """Record reviewed dependencies locally before starting workers."""
    source, browser = score_paths()
    if source == browser:
        raise ValueError("The manifests must be distinct")
    code = _json(source_manifest())
    assets = _json(browser_manifest())
    _publish(source, code)
    _publish(browser, assets)
    return {"source_sha256": digest(source), "browser_sha256": digest(browser)}


if __name__ == "__main__":
    if sys.argv[1:] != ["prepare"]:
        raise SystemExit("Usage: python -m meanflow_score_config prepare")
    print(json.dumps(prepare(), sort_keys=True))
