"""Explicit per-process launcher. Importing this module alone changes nothing."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.machinery as machinery
import json
import multiprocessing
import os
from pathlib import Path
import re
import runpy
import stat
import sys
import traceback

if __package__:
    from .meanflow_patch import MODULES, IncompatibleEngine, adapt
else:
    from meanflow_patch import MODULES, IncompatibleEngine, adapt

_ACTIVE = None
_PARENT = "MEANFLOW_RESIDENT_SOURCE_ID"


def _require(ok, reason):
    if not ok:
        raise IncompatibleEngine(reason)


def _source(spec, name):
    _require(spec is not None and isinstance(spec.loader, machinery.SourceFileLoader),
             f"missing filesystem source for {name}")
    path = Path(spec.origin).resolve(strict=True)
    _require(path.is_file() and path.suffix == ".py", f"unsupported source for {name}")
    return path


def _locate(name):
    # Resolve one level at a time without importing or running any package code.
    search = None
    parts = name.split(".")
    for count in range(1, len(parts)+1):
        prefix = ".".join(parts[:count])
        spec = machinery.PathFinder.find_spec(prefix, search)
        _require(spec is not None, f"missing engine component {prefix}")
        if count < len(parts):
            search = spec.submodule_search_locations
            _require(search is not None, f"expected engine package {prefix}")
    return _source(spec, name)


def _configured():
    name = os.environ.get("MEANFLOW_CONFIG")
    _require(name, "set MEANFLOW_CONFIG to your local JSON file")
    try:
        config = Path(name).resolve(strict=True)
        data = json.loads(config.read_bytes())
        pins = data["resident"]["source_sha256"]
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        raise IncompatibleEngine("cannot read the local resident configuration") from None
    _require(isinstance(pins, dict) and set(pins) == set(MODULES), "expected three source pins")
    _require(all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in pins.values()),
             "expected full lowercase SHA-256 values")
    return config, pins, data.get("train")


def _credential(config, train):
    """Open relative to the JSON, without following links or leaving a path in errors."""
    try:
        name = train["auth_file"]
        if not isinstance(name, str) or not name or name.endswith("/"):
            raise ValueError
        path = Path(os.path.abspath(config.parent / name))
        if path.is_relative_to(Path(__file__).resolve().parent):
            raise ValueError
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        directory = os.open(path.anchor, flags | os.O_DIRECTORY)
        try:
            for index, part in enumerate(path.parts[1:], 1):
                try:
                    os.stat(".git", dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    raise ValueError
                if index == len(path.parts) - 1:
                    break
                child = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
                os.close(directory)
                directory = child
            fd = os.open(path.name, flags | os.O_NONBLOCK, dir_fd=directory)
            try:
                info = os.fstat(fd)
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1
                        or info.st_size != 48):
                    raise ValueError
                raw = os.read(fd, 49)
                if not re.fullmatch(b"[0-9a-f]{48}", raw):
                    raise ValueError
            finally:
                os.close(fd)
        finally:
            os.close(directory)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        raise IncompatibleEngine("train.auth_file must be a private 0600 key file outside a checkout") from None
    return raw.decode("ascii"), (name, str(path))


def _prepare(pins=None):
    sources = {}
    hashes = {}
    for key, name in MODULES.items():
        path = _locate(name)
        raw = path.read_bytes()
        hashes[key] = hashlib.sha256(raw).hexdigest()
        if pins is not None:
            _require(pins[key] == hashes[key], f"unapproved engine source for {name}")
        sources[name] = (path, hashes[key], adapt(key, raw, str(path)))
    return sources, hashes


class _Loader(machinery.SourceFileLoader):
    def __init__(self, name, path, digest, code):
        super().__init__(name, str(path))
        self.digest = digest
        self.code = code

    def get_code(self, fullname):
        _require(fullname == self.name and
                 hashlib.sha256(Path(self.path).read_bytes()).hexdigest() == self.digest,
                 f"engine source changed before import of {fullname}")
        return self.code


class _Finder:
    def __init__(self, sources, pins):
        self.sources = sources
        self.identity = hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.sources:
            return None
        origin, digest, code = self.sources[fullname]
        spec = machinery.PathFinder.find_spec(fullname, path, target)
        _require(_source(spec, fullname) == origin, f"unexpected engine location for {fullname}")
        spec.loader = _Loader(fullname, origin, digest, code)
        return spec


def install():
    """Validate all sources before enabling the adapter in this interpreter only."""
    config, pins, _ = _configured()
    return _install(config, pins)


def _install(config, pins):
    global _ACTIVE
    if _ACTIVE is not None:
        _require(_ACTIVE in sys.meta_path and
                 all(_ACTIVE.sources[v][1] == pins[k] for k, v in MODULES.items()),
                 "the resident configuration changed after activation")
        return _ACTIVE
    _require(not set(MODULES.values()).intersection(sys.modules), "install before importing the engine")
    sources, hashes = _prepare(pins)
    finder = _Finder(sources, hashes)
    _require(os.environ.get(_PARENT, finder.identity) == finder.identity, "worker pins differ from parent")
    os.environ["MEANFLOW_CONFIG"] = str(config)
    os.environ[_PARENT] = finder.identity
    sys.meta_path.insert(0, finder)
    _ACTIVE = finder
    return finder


def _probe():
    _require(_ACTIVE is not None and _ACTIVE in sys.meta_path, "worker did not activate the adapter")
    for name, (path, _, code) in _ACTIVE.sources.items():
        spec = _ACTIVE.find_spec(name, [str(path.parent)])
        _require(spec.loader.get_code(name) is code, f"unexpected loader for {name}")


class _SafeOutput:
    """Filter conventional Python stream writes during engine startup and execution."""
    def __init__(self, stream, redact):
        self.stream, self.redact = stream, redact

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        self.stream.write(self.redact(text))
        return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)


def _serve(args):
    for arg in args:
        flag = arg.partition("=")[0].lower().replace("_", "-")
        _require(not (flag.startswith("--") and any(option.startswith(flag) for option in
                      ("--admin-api-key", "--api-key"))), "do not put credentials on the command line")
    config, pins, train = _configured()
    key, paths = _credential(config, train)
    _require(not any(key in arg for arg in args), "do not put credentials on the command line")
    _install(config, pins)

    def redact(text):
        for value in (key, str(config), paths[1]):
            text = text.replace(value, "[private]")
        # A relative key filename can be short. Avoid replacing unrelated text.
        text = re.sub(r"(?<![\w.-])" + re.escape(paths[0]) + r"(?![\w.-])", "[private]", text)
        return re.sub(r'(?m)^(\s*File ")[^"\n]*/([^"/\n]+", line \d+)', r'\1\2', text)

    # Keep this script as __main__ so spawned workers re-enter the adapter.
    # Modify only the Python argument list, never the OS launch arguments.
    original = sys.argv
    try:
        sys.argv = ["sglang.launch_server", *args, "--admin-api-key", key]
        with redirect_stdout(_SafeOutput(sys.stdout, redact)), redirect_stderr(_SafeOutput(sys.stderr, redact)):
            runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=False)
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and (exc.code is None or isinstance(exc.code, int)):
            raise
        detail = traceback.format_exc()
        if redact(detail) != detail:
            raise IncompatibleEngine(redact(detail)) from None
        raise
    finally:
        sys.argv = original


def _main(args):
    if args == ["inspect"]:
        _, hashes = _prepare()
        print(json.dumps({"resident": {"source_sha256": hashes}}, indent=2))
        return
    if args == ["check"]:
        install()
        _probe()
        child = multiprocessing.get_context("spawn").Process(target=_probe)
        child.start()
        child.join()
        _require(child.exitcode == 0, "spawned worker compatibility check failed")
        print("Source pins and interfaces verified in parent and spawned worker. No engine started.")
        return
    if args[:2] == ["serve", "--"] and len(args) > 2:
        _serve(args[2:])
        return
    raise SystemExit("usage: meanflow_boot.py inspect | check | serve -- ENGINE_ARGUMENTS...")


if __name__ == "__main__":
    try:
        _main(sys.argv[1:])
    except IncompatibleEngine as exc:
        raise SystemExit(str(exc)) from None
elif __name__ == "__mp_main__" and _PARENT in os.environ:
    install()
