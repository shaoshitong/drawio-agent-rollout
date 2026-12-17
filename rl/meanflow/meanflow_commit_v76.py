"""A14 resident sampling and every-step 32-rank optimizer plus complete HF archive."""

import fcntl, concurrent.futures, hashlib, json, os, random, shutil, time
from pathlib import Path
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from meanflow_bus_v18 import weight_spec

from meanflow_replay_v76 import A14_RUN, B12_RUN, cursor_after


def write_hf(folder, src, weights):
    folder.mkdir()
    index = json.loads((src / "model.safetensors.index.json").read_text())
    spec = weight_spec(src)
    static = sorted(set(spec) - set(weights))
    assert len(static) == 135, static[:12]
    mapping = {}
    for f in src.iterdir():
        if (
            f.name not in ("meanflow_checksums.json", "model.safetensors.index.json")
            and f.is_file()
            and f.suffix != ".safetensors"
        ):
            shutil.copyfile(f, folder / f.name)
    for idx, group in enumerate([static, sorted(weights)]):
        tensors = {}
        size = 0
        part = 0
        for key in group:
            if idx == 0:
                with safe_open(src / index["weight_map"][key], framework="pt", device="cpu") as f:
                    t = f.get_tensor(key)
            else:
                t = weights[key]
            assert tuple(t.shape) == spec[key][0]
            tensors[key] = t
            size += t.numel() * t.element_size()
            if size >= 3 << 30 or key == group[-1]:
                name = f"model-{idx}-{part:04d}.safetensors"
                save_file(tensors, folder / name, metadata={"format": "pt"})
                mapping.update({k: name for k in tensors})
                size = 0
                part += 1
                tensors = {}
    index["weight_map"] = mapping
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    assert weight_spec(folder) == spec
    for f in folder.iterdir():
        with f.open("rb") as h:
            os.fsync(h.fileno())


def verify_file(folder, name, expected):
    p = folder / name
    if (
        not p.is_file()
        or p.is_symlink()
        or p.resolve().parent not in {folder.resolve(), (folder / "hf").resolve()}
    ):
        raise ValueError(name)
    if p.stat().st_size != expected[0]:
        raise ValueError(("size mismatch", name))
    with p.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected[1]:
            raise ValueError(("digest mismatch", name))


def verify_archive(folder, rank, world, signature=None):
    if not (folder / "VERIFIED").is_file():
        raise RuntimeError("Unverified checkpoint")
    meta = json.loads((folder / "COMMITTED.json").read_bytes())
    assert len(bytes.fromhex(meta["policy_checksum"])) == 32
    if signature is not None:
        assert meta["signature"] == signature
    assert meta["world"] == world and folder.name == f"step-{meta['step']:05d}"
    if meta["run"] == B12_RUN:
        assert world == 12 and meta["step"] == 20 and meta["cursor"] == 960
    else:
        assert world == 32 and meta["run"] == A14_RUN and 20 < meta["step"] <= 1000
        assert meta["cursor"] == cursor_after(meta["step"])
    files = meta["files"]
    assert all(f"rank-{i:02d}.pt" in files for i in range(world))
    hf = sorted(n for n in files if n.startswith("hf/"))
    assert "hf/model.safetensors.index.json" in hf and 0 <= rank < world
    assert set(files) == set(hf) | {f"rank-{i:02d}.pt" for i in range(world)}
    if world == 32:
        assert _valid_sha(meta["signature"]) and _valid_sha(meta["policy_checksum"])
        assert (folder / "VERIFIED").read_bytes() == b"yes"
        assert all((folder / f"verified-{i:02d}").read_bytes() == b"yes" for i in range(world))
        assert set(hf) == {"hf/" + n for n in _hf_names(folder / "hf")}
    for k in [f"rank-{rank:02d}.pt", *hf[rank::world]]:
        verify_file(folder, k, files[k])
    return meta


def _publish_metadata(tmp, path, writer, b):
    import errno, stat

    def identity(s):
        if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_size != len(b):
            return None
        return s.st_dev, s.st_ino, stat.S_IFMT(s.st_mode), s.st_size

    def absent(p):
        try:
            os.lstat(p)
        except FileNotFoundError as error:
            if error.errno != errno.ENOENT:
                raise
            return True
        return False

    # Hold the exclusive creator's descriptor through verification to pin the inode.
    key = identity(os.fstat(writer.fileno()))
    if not key or identity(os.lstat(tmp)) != key:
        raise ValueError(("unexpected metadata temporary file", str(tmp)))
    if not absent(path):
        raise FileExistsError(errno.EEXIST, "metadata target exists", str(path))
    try:
        os.replace(tmp, path)
    except FileNotFoundError as error:
        # The server may have applied the rename before the client received ENOENT.
        # Do not retry or accept an unrelated marker with the same contents.
        if error.errno != errno.ENOENT or not absent(tmp) or identity(os.lstat(path)) != key:
            raise
        with open(
            path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
        ) as check:
            if identity(os.fstat(check.fileno())) != key or check.read(len(b) + 1) != b:
                raise
            if (
                identity(os.fstat(writer.fileno())) != key
                or identity(os.lstat(path)) != key
                or not absent(tmp)
            ):
                raise
        print(
            "DURABLE_RENAME_CONFIRMED",
            json.dumps(
                dict(
                    errno=error.errno,
                    dev=key[0],
                    ino=key[1],
                    mode=key[2],
                    size=key[3],
                    sha256=hashlib.sha256(b).hexdigest(),
                ),
                sort_keys=True,
            ),
            flush=True,
        )


def durable(path, b):
    tmp = path.with_name(path.name + ".tmp")
    assert not path.exists()
    with tmp.open("xb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
        _publish_metadata(tmp, path, f, b)


def archive(path, out):
    target = out / path.name
    assert not target.exists()
    tmp = target.with_name(target.name + ".tmp")
    if path.is_dir():
        tmp.mkdir()
    entries = {}
    for f in sorted(path.iterdir()) if path.is_dir() else [path]:
        dst = tmp / f.name if path.is_dir() else tmp
        digest = hashlib.sha256()
        with f.open("rb") as r, dst.open("xb") as w:
            pending = 0
            while b := r.read(8 << 20):
                digest.update(b)
                w.write(b)
                pending += len(b)
                # Bound unflushed NFS writes per background writer to 256 MiB.
                if pending >= 256 << 20:
                    w.flush()
                    os.fsync(w.fileno())
                    pending = 0
            w.flush()
            os.fsync(w.fileno())
        assert f.stat().st_size == dst.stat().st_size
        entries[str(f.relative_to(path.parent))] = (dst.stat().st_size, digest.hexdigest())
    os.replace(tmp, target)
    return entries


def stream_snapshot(f, snap, device, event):
    if device is None:
        # Already-frozen CPU views alias the verified parked backup. The
        # writer must complete before its owner restores device storage.
        assert event is None
        torch.save(snap, f)
    else:
        # The native step-21 optimizer self-test still uses a stream event.
        torch.cuda.set_device(device)
        event.synchronize()
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            torch.save(snap, f)
    f.flush()
    os.fsync(f.fileno())


# Reuse the eight independently verified CPU copies from the phase owner.
import re
import stat

if not __debug__:
    raise RuntimeError("Safety assertions are required")

_HF_VERIFIED = "MEANFLOW_HF.verified"
_HF_MANIFEST = "MEANFLOW_HF.json"
_HF_HASH = "MEANFLOW_HF.sha256"
from functools import lru_cache
from meanflow_runtime import pin


@lru_cache(maxsize=1)
def _hf_aux():
    """Keep exactly the non-weight members of the trusted parent publication."""
    path = directory("resume") / "COMMITTED.json"
    raw = _regular(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == pin("parent_manifest")
    doc = json.loads(raw)
    assert (doc["run"], doc["step"], doc["world"]) == (B12_RUN, 20, 12)
    entries = [s[3:] for s in doc["files"] if s.startswith("hf/")]
    assert len(entries) == 42 and all(s == Path(s).name and s not in ("", ".", "..") for s in entries)
    names = frozenset(s for s in entries if not s.endswith(".safetensors"))
    required = {
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "processor_config.json",
        "tiktoken.model",
        "tokenizer_config.json",
    }
    assert len(names) == 9 and required <= names and all(s.endswith(".py") for s in names - required)
    return names


def _sync_dir(p):
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _regular(p):
    assert p.resolve() == p and stat.S_ISREG(p.lstat().st_mode), p
    return p


def _valid_sha(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def _hf_names(folder):
    assert folder.resolve() == folder and folder.is_dir()
    names = {_regular(f).name for f in folder.iterdir()}
    index = json.loads((folder / "model.safetensors.index.json").read_bytes())
    mapping = index["weight_map"]
    assert len(mapping) == 1439 and set(mapping.values()).isdisjoint(_hf_aux())
    assert names == set(mapping.values()) | _hf_aux()
    assert all(re.fullmatch(r"model-[01]-[0-9]{4}\.safetensors", q) for q in mapping.values())
    assert sum(q.startswith("model-0-") for q in mapping.values()) == 135
    return sorted(names)


def _hf_signature(hf):
    """Hash every actual file. Pin input identities across the read."""
    files = {}
    for name in _hf_names(hf):
        p = hf / name
        with p.open("rb") as f:
            s = os.fstat(f.fileno())
            digest = hashlib.file_digest(f, "sha256").hexdigest()
            t = p.lstat()
            assert s.st_size > 0 and (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) == (
                t.st_dev,
                t.st_ino,
                t.st_size,
                t.st_mtime_ns,
            )
        files["hf/" + name] = [s.st_size, digest]
    return files


from meanflow_runtime import checked_root, directory, run_name

_RUN32 = run_name()
_LOCAL32 = checked_root() / _RUN32
_REMOTE32 = directory("archive_root") / _RUN32
_LEAD32 = (0, 8, 16, 24)
_KEEP32 = 5


def _owned32(path):
    """Never resolve through symlinks or accept a different experiment."""
    assert A14_RUN == _RUN32 and path in (_LOCAL32, _REMOTE32)
    assert path.is_absolute() and path.resolve() == path and path.name == _RUN32


def _manifest32(folder, signature, step, verified):
    """Inspect the immutable archive manifest and, on retention, every rank receipt."""
    _owned32(folder.parent)
    assert folder.parent == _REMOTE32 and type(step) is int and 20 < step <= 1000
    assert folder == _REMOTE32 / f"step-{step:05d}" and folder.resolve() == folder and folder.is_dir()
    assert _valid_sha(signature)
    raw = _regular(folder / "COMMITTED.json").read_bytes()
    m = json.loads(raw)
    assert set(m) == {"files", "signature", "step", "run", "world", "cursor", "policy_checksum"}
    assert (m["run"], m["signature"], m["step"], m["world"], m["cursor"]) == (
        _RUN32,
        signature,
        step,
        32,
        cursor_after(step),
    )
    assert _valid_sha(m["policy_checksum"])
    files = m["files"]
    ranks = {f"rank-{i:02d}.pt" for i in range(32)}
    hf = {n for n in files if n.startswith("hf/")}
    assert len(hf) == 42 and set(files) == ranks | hf
    assert all(
        n == "hf/" + Path(n).name
        and (Path(n).name in _hf_aux() or re.fullmatch(r"model-[01]-[0-9]{4}\.safetensors", Path(n).name))
        for n in hf
    )
    assert all("hf/" + n in hf for n in _hf_aux())
    assert all(type(z) is int and z > 0 and _valid_sha(h) for z, h in files.values())
    if verified:
        assert _regular(folder / "VERIFIED").read_bytes() == b"yes"
        for i in range(32):
            assert _regular(folder / f"verified-{i:02d}").read_bytes() == b"yes"
    return m, hashlib.sha256(raw).hexdigest()


def _peer_names32(rank, files):
    # The verifier of each optimizer part runs on a different host from its writer.
    # Rank 0 uploads HF. Only hosts 1, 2 and 3 independently hash those files.
    assert type(rank) is int and 0 <= rank < 32
    peer = (rank + 8) % 32
    hf = sorted(n for n in files if n.startswith("hf/"))
    return [f"rank-{peer:02d}.pt"] + (hf[rank - 8 :: 24] if rank >= 8 else [])


def _readback32(folder, rank, m):
    files = m["files"]
    for n in _peer_names32(rank, files):
        p = _regular(folder / n)
        before = _file_id32(p.lstat())
        verify_file(folder, n, files[n])
        assert before == _file_id32(p.lstat()), ("archive member changed", n)
    # Each uploader already compared its part to the manifest. A different
    # machine also validates the published receipt and checks file membership.
    peer = (rank + 8) % 32
    part = json.loads(_regular(folder / f"part-{peer:02d}.json").read_bytes())
    names = {f"rank-{peer:02d}.pt"}
    if peer == 0:
        names.update("hf/" + n for n in _hf_names(folder / "hf"))
    assert part == {k: files[k] for k in names}


def _file_id32(s):
    assert stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and s.st_size > 0
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _dir_id32(s):
    assert stat.S_ISDIR(s.st_mode)
    return (s.st_dev, s.st_ino)


def _inventory32(d, expected):
    """Require an exact two-level inventory bound to regular files, not globs."""
    assert d.is_absolute() and d.resolve() == d
    key = _dir_id32(d.lstat())
    assert key[0] == d.parent.stat().st_dev
    root_names = {n for n in expected if "/" not in n} | {"hf"}
    child_names = {n[3:] for n in expected if n.startswith("hf/")}
    assert len(child_names) == 42 and all(Path(n).name == n for n in child_names)
    assert {p.name for p in d.iterdir()} == root_names
    hf = d / "hf"
    hd = _dir_id32(hf.lstat())
    assert hd[0] == key[0] and {p.name for p in hf.iterdir()} == child_names
    assert expected == (root_names - {"hf"}) | {"hf/" + n for n in child_names}
    ids = {n: _file_id32((d / n).lstat()) for n in sorted(expected)}
    assert all(v[0] == key[0] for v in ids.values()) and len(set(ids.values())) == len(ids)
    return dict(root=key, hf=hd, files=ids)


def _drop32(parent, label, plan):
    """Quarantine exactly one reviewed directory. Recheck every inode before unlink."""
    _owned32(parent)
    assert parent == Path(plan["parent"]) and label == plan["label"] and re.fullmatch(r"step-\d{5}", label)
    assert 20 < int(label[5:]) == plan["step"] - _KEEP32 <= 1000 - _KEEP32 and plan["run"] == _RUN32
    assert plan["owner"] in _LEAD32 and (parent == _LOCAL32 or plan["owner"] == 0)
    assert set(plan["retained"]) == set(range(plan["step"] - _KEEP32 + 1, plan["step"] + 1))
    for n, digest in plan["retained"].items():
        assert _manifest32(_REMOTE32 / f"step-{n:05d}", plan["signature"], n, True)[1] == digest
    inv = plan["inventory"]
    names = set(inv["files"])
    assert _inventory32(parent / label, names) == inv
    assert _dir_id32(parent.lstat()) == plan["parent_id"]
    from contextlib import ExitStack

    with ExitStack() as stack:

        def directory(name, expected, base=None):
            fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=base)
            stack.callback(os.close, fd)
            assert _dir_id32(os.fstat(fd)) == expected
            return fd

        root = directory(parent, plan["parent_id"])
        quarantine = label + ".retired"
        # Exclusive creation prevents a rename from replacing an existing object.
        os.mkdir(quarantine, mode=0o700, dir_fd=root)
        qid = _dir_id32(os.stat(quarantine, dir_fd=root, follow_symlinks=False))
        q = directory(quarantine, qid, root)
        assert _dir_id32(os.stat(label, dir_fd=root, follow_symlinks=False)) == inv["root"]
        os.replace(label, label, src_dir_fd=root, dst_dir_fd=q)
        assert _inventory32(parent / quarantine / label, names) == inv
        target = directory(label, inv["root"], q)
        hf = directory("hf", inv["hf"], target)
        for n in sorted(names):
            fd = hf if n.startswith("hf/") else target
            leaf = Path(n).name
            assert _file_id32(os.stat(leaf, dir_fd=fd, follow_symlinks=False)) == inv["files"][n]
            os.unlink(leaf, dir_fd=fd)
        for parent_fd, name, identity in (
            (target, "hf", inv["hf"]),
            (q, label, inv["root"]),
            (root, quarantine, qid),
        ):
            assert _dir_id32(os.stat(name, dir_fd=parent_fd, follow_symlinks=False)) == identity
            os.rmdir(name, dir_fd=parent_fd)
    assert not os.path.lexists(parent / label) and not os.path.lexists(parent / quarantine)


def _hot_id(path, run, signature, step, cursor, transfer_sha256):
    assert run == A14_RUN == _RUN32 and _valid_sha(signature)
    assert type(step) is int and 20 < step <= 1000
    assert type(cursor) is int and cursor == cursor_after(step) and _valid_sha(transfer_sha256)
    assert (
        path.is_absolute()
        and path.resolve() == path
        and path.parent.name == run
        and path.name == "step-%05d" % step
    )
    return dict(
        run=run,
        signature=signature,
        world=32,
        step=step,
        cursor=cursor,
        path=str(path),
        transfer_sha256=transfer_sha256,
    )


def _meta(path, run, signature, step, cursor, sha256=None):
    # A local HF receipt is never a full VERIFIED checkpoint. The 32-rank
    # archive verification protocol alone may publish that marker.
    assert path.is_dir() and _regular(path / _HF_VERIFIED).read_bytes() == b"yes"
    body = _regular(path / _HF_MANIFEST).read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    assert _regular(path / _HF_HASH).read_bytes() == digest.encode()
    if sha256 is not None:
        assert _valid_sha(sha256) and sha256 == digest
    doc = json.loads(body)
    identity = _hot_id(path, run, signature, step, cursor, doc["transfer_sha256"])
    assert doc == dict(identity, files=doc["files"])
    assert body == json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    assert set(doc["files"]) == {"hf/" + n for n in _hf_names(path / "hf")} and len(doc["files"]) == 42
    assert all(type(n) is int and n > 0 and _valid_sha(h) for n, h in doc["files"].values())
    return dict(identity, sha256=digest), doc["files"]


def verify_hot(path, run, signature, step, cursor, sha256=None):
    """Re-read an export. Supply the agreed sha256 to bind it to the four-leader receipt."""
    path = Path(path)
    receipt, files = _meta(path, run, signature, step, cursor, sha256)
    assert _hf_signature(path / "hf") == files
    return receipt


def _stage_hot(identity, src, weights):
    path = Path(identity["path"])
    parent = path.parent
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert parent.resolve() == parent and parent.stat().st_dev == parent.parent.stat().st_dev
    tmp = parent / (path.name + ".tmp")
    assert not os.path.lexists(path) and not os.path.lexists(tmp)
    spec = weight_spec(src)
    from meanflow_bus_v18 import actor_spec

    assert len(spec) == 1439 and len(weights) == 1304 and set(weights) == set(actor_spec(src))
    assert all(
        w.device.type == "cpu"
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and spec[k] == (tuple(w.shape), "BF16")
        for k, w in weights.items()
    )
    index = json.loads((src / "model.safetensors.index.json").read_bytes())
    total = index["metadata"]["total_size"]
    assert type(total) is int and total > 0 and shutil.disk_usage(parent).free > total
    tmp.mkdir(mode=0o700)
    write_hf(tmp / "hf", src, weights)
    _sync_dir(tmp / "hf")
    files = _hf_signature(tmp / "hf")
    doc = dict(identity, files=files)
    body = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(body).hexdigest()
    durable(tmp / _HF_MANIFEST, body)
    durable(tmp / _HF_HASH, digest.encode())
    _sync_dir(tmp)
    return dict(identity, sha256=digest)


def _publish_hot(receipt):
    path = Path(receipt["path"])
    tmp = path.parent / (path.name + ".tmp")
    assert not os.path.lexists(path) and tmp.resolve() == tmp and tmp.is_dir()
    assert hashlib.sha256(_regular(tmp / _HF_MANIFEST).read_bytes()).hexdigest() == receipt["sha256"]
    durable(tmp / _HF_VERIFIED, b"yes")
    _sync_dir(tmp)
    assert not os.path.lexists(path)
    os.replace(tmp, path)
    _sync_dir(path.parent)
    assert {p.name for p in path.iterdir()} == {"hf", _HF_MANIFEST, _HF_HASH, _HF_VERIFIED}
    ack, _ = _meta(
        path, receipt["run"], receipt["signature"], receipt["step"], receipt["cursor"], receipt["sha256"]
    )
    assert ack == receipt
    return ack


def _leaders(ctrl, rank, identity, phase, task):
    # Report local SSD failures on every rank instead of stranding peers at a barrier.
    value = error = None
    if rank in _LEAD32:
        try:
            value = task()
        except Exception as e:
            error = (type(e).__name__, getattr(e, "errno", None))
    peers = [None] * 32
    dist.all_gather_object(peers, (rank, identity, phase, value, error), group=ctrl)
    failures = [(r, e) for r, _, _, _, e in peers if e is not None]
    if failures:
        raise RuntimeError(("A14 export", phase, failures))
    for i, (r, ident, kind, item, _) in enumerate(peers):
        assert r == i and ident == identity and kind == phase
        assert (item is not None) == (r in _LEAD32)
    a = peers[0][3]
    assert (
        all(a == peers[j][3] for j in _LEAD32)
        and a == dict(identity, sha256=a["sha256"])
        and _valid_sha(a["sha256"])
    ), phase
    return a


def _checkpoint_files(folder, receipt, run, signature, step, cursor):
    # Rank zero uploads this very directory. No hot namespace, extra link or
    # second persistent copy can outlive the local five-generation retention.
    assert folder == Path(receipt["path"]) and folder.resolve() == folder
    ack, files = _meta(folder, run, signature, step, cursor, receipt["sha256"])
    assert ack == receipt
    for name, (size, _) in files.items():
        assert _regular(folder / name).stat().st_size == size
    return files


class Checkpoints:
    def __init__(self, rank, src, local, remote, run, signature):
        _owned32(local)
        _owned32(remote)
        assert local == _LOCAL32 and remote == _REMOTE32 and run == _RUN32
        assert type(rank) is int and rank in range(32) and _valid_sha(signature)
        self.rank = rank
        self.src = src
        self.local = local
        self.remote = remote
        self.run = run
        self.signature = signature
        self.work = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.net = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.jobs = []
        self._exports = {}
        self._confirmed = {}

    @torch.no_grad()
    def export(self, step, cursor, staged, transfer_sha256, ctrl):
        """Archive only. All 32 ranks keep staged live for link.deliver."""
        assert dist.get_world_size() == dist.get_world_size(group=ctrl) == 32
        assert dist.get_rank() == self.rank == dist.get_rank(group=ctrl)
        assert dist.get_backend(ctrl) == "gloo" and self.rank in range(32)
        assert len(staged) == (1304 if self.rank in range(0, 32, 4) else 0)
        path = self.local / ("step-%05d" % step)
        identity = _hot_id(path, self.run, self.signature, step, cursor, transfer_sha256)
        assert step not in self._exports
        receipt = _leaders(
            ctrl, self.rank, identity, "prepare", lambda: _stage_hot(identity, self.src, staged)
        )
        done = _leaders(ctrl, self.rank, identity, "publish", lambda: _publish_hot(receipt))
        assert done == receipt
        self._exports[step] = done.copy()
        if self.rank in _LEAD32:
            print(
                "HF_EXPORTED",
                self.rank,
                "step",
                done["step"],
                "cursor",
                done["cursor"],
                "world",
                done["world"],
                flush=True,
            )
        return done

    def save(self, step, cursor, weights, optimizer, policy, lookahead=None, *, snap):
        self.check()
        assert self.run == A14_RUN and step > 20 and cursor == cursor_after(step)
        assert self.rank in range(32) and dist.get_world_size() == 32 and dist.get_rank() == self.rank
        assert lookahead is None and step in self._exports and self._exports[step]["cursor"] == cursor
        assert self.local.resolve() == self.local and self.remote.resolve() == self.remote
        assert self.local != self.remote and self.local.name == self.remote.name == self.run
        if self.rank == 0:
            assert _valid_sha(policy) and weights == self._exports[step]
            weights = weights.copy()
        else:
            assert policy is None and weights is None
        optimizer.wait_for_snapshot()
        assert snap["format"] == "master32.v1" and list(snap["state"]) == list(range(1304))
        assert len(snap["param_groups"]) == 1 and snap["param_groups"][0]["params"] == list(range(1304))
        assert sum("step" in slots for slots in snap["state"].values()) == 1274
        assert all(
            set(slots) in ({"master"}, {"master", "step", "exp_avg", "exp_avg_sq"})
            and all(
                flag is False and x.device.type == "cpu" and x.dtype == torch.float32
                for flag, x in slots.values()
            )
            for slots in snap["state"].values()
        )
        assert snap["world"] == 32 and snap["rank"] == self.rank and snap["run"] == self.run
        assert snap["step"] == step and snap["cursor"] == cursor and snap["signature"] == self.signature
        assert set(snap) == {
            "format",
            "state",
            "param_groups",
            "rank",
            "step",
            "cursor",
            "signature",
            "run",
            "rng",
            "torch_rng",
            "cuda_rng",
            "world",
        }
        assert all(
            x.device.type == "cpu" and x.dtype == torch.uint8 and x.ndim == 1 and x.numel() > 0
            for x in (snap["torch_rng"], snap["cuda_rng"])
        )
        random.Random(0).setstate(snap["rng"])
        from meanflow_budget_v15 import host_status

        print("HOST_SNAPSHOT", self.rank, step, json.dumps(host_status()), flush=True)
        optimizer.local_writer = self.work.submit(self.write, step, snap, weights, policy, None, None)
        self.jobs.append(optimizer.local_writer)

    def before_update(self):
        if self.jobs:
            self.jobs[-1].result()

    def write(self, step, snap, weights, policy, device, event):
        tag = f"step-{step:05d}"
        folder = self.local / tag
        assert folder.resolve() == folder and tag == "step-%05d" % snap["step"] and snap["world"] == 32
        assert folder.is_dir() and _regular(folder / _HF_VERIFIED).read_bytes() == b"yes"
        assert _regular(folder / _HF_HASH).read_bytes() == self._exports[step]["sha256"].encode()
        filename = f"rank-{self.rank:02d}.pt"
        tmp = folder / (filename + ".tmp")
        with tmp.open("xb") as f:
            stream_snapshot(f, snap, device, event)
        assert not os.path.lexists(folder / filename)
        os.replace(tmp, folder / filename)
        paths = [folder / filename]
        expected_hf = None
        if self.rank == 0:
            expected_hf = _checkpoint_files(folder, weights, self.run, self.signature, step, snap["cursor"])
            paths.append(folder / "hf")
        durable(
            folder / (filename + ".ready"),
            json.dumps({"step": step, "rank": self.rank, "cursor": snap["cursor"]}).encode(),
        )
        from meanflow_budget_v15 import host_status

        _sync_dir(folder)
        _sync_dir(self.local)
        print("LOCAL_COMMIT", self.rank, step, json.dumps(host_status()), flush=True)
        return self.net.submit(self.upload, tag, paths, snap["world"], snap["cursor"], policy, expected_hf)

    def upload(self, tag, paths, world, cursor, policy, expected_hf):
        assert world == 32 and self.rank in range(world) and self.run == A14_RUN
        assert self.remote.resolve() == self.remote and self.local.resolve() == self.local
        assert re.fullmatch("step-[0-9]{5}", tag) and int(tag[5:]) > 20
        assert cursor == cursor_after(int(tag[5:])) and not os.path.lexists(self.remote / tag)
        assert (self.rank == 0) == (expected_hf is not None) == (policy is not None)
        assert paths == [self.local / tag / f"rank-{self.rank:02d}.pt"] + (
            [self.local / tag / "hf"] if self.rank == 0 else []
        )
        staging = self.remote / (tag + ".tmp")
        assert staging.resolve() == staging
        staging.mkdir(parents=True, exist_ok=True)
        data = {}
        # This runs only in self.net. Two upload lanes on each physical SSD.
        # Never hold a lane while waiting for another rank or a retention barrier.
        lane = self.local / f"meanflow_upload_{self.rank % 2}.lock"
        assert not lane.is_symlink() and lane.resolve().parent == self.local.resolve()
        with lane.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for p in paths:
                data.update(archive(p, staging))
        if self.rank == 0:
            assert {k: list(v) for k, v in data.items() if k.startswith("hf/")} == expected_hf
        durable(staging / f"part-{self.rank:02d}.json", json.dumps(data).encode())
        if self.rank == 0:
            parts = [staging / f"part-{i:02d}.json" for i in range(world)]
            while not all(p.exists() for p in parts):
                time.sleep(5)
            files = {}
            for i, p in enumerate(parts):
                part = json.loads(_regular(p).read_bytes())
                assert set(part) == {f"rank-{i:02d}.pt"} | (set(expected_hf) if i == 0 else set())
                assert not files.keys() & part.keys()
                files.update(part)
            assert all(files[k] == v for k, v in expected_hf.items())
            assert all(type(z) is int and z > 0 and _valid_sha(digest) for z, digest in files.values())
            assert sum(k.endswith(".pt") for k in files) == world
            assert "hf/model.safetensors.index.json" in files
            durable(
                staging / "COMMITTED.json",
                json.dumps(
                    dict(
                        files=files,
                        world=world,
                        cursor=cursor,
                        step=int(tag[5:]),
                        signature=self.signature,
                        run=self.run,
                        policy_checksum=policy,
                    )
                ).encode(),
            )
            assert not os.path.lexists(self.remote / tag)
            os.replace(staging, self.remote / tag)
            print("ARCHIVE_COMMIT", tag, len(files), flush=True)
        # All ranks wait for a published immutable manifest before retention.
        while not (self.remote / tag / "COMMITTED.json").is_file():
            time.sleep(5)

        current, digest = _manifest32(self.remote / tag, self.signature, int(tag[5:]), False)
        assert current["world"] == world and current["cursor"] == cursor
        if self.rank == 0:
            assert current["policy_checksum"] == policy
        for k, (z, h) in data.items():
            assert current["files"][k] == [z, h]
        _readback32(self.remote / tag, self.rank, current)
        assert (
            hashlib.sha256(_regular(self.remote / tag / "COMMITTED.json").read_bytes()).hexdigest() == digest
        )
        durable(self.remote / tag / f"verified-{self.rank:02d}", b"yes")
        if self.rank == 0:
            while not all((self.remote / tag / f"verified-{i:02d}").exists() for i in range(world)):
                time.sleep(5)
            assert all(
                _regular(self.remote / tag / f"verified-{i:02d}").read_bytes() == b"yes" for i in range(world)
            )
            assert (
                hashlib.sha256(_regular(self.remote / tag / "COMMITTED.json").read_bytes()).hexdigest()
                == digest
            )
            durable(self.remote / tag / "VERIFIED", b"yes")
            print("ARCHIVE_VERIFIED", tag, digest, len(current["files"]), flush=True)
        while not (self.remote / tag / "VERIFIED").exists():
            time.sleep(5)
        assert _regular(self.remote / tag / "VERIFIED").read_bytes() == b"yes"
        if self.rank not in _LEAD32:
            return
        step = int(tag[5:])
        assert _manifest32(self.remote / tag, self.signature, step, True) == (current, digest)
        self._confirmed[step] = digest
        if step <= 20 + _KEEP32:
            return
        for parent in (self.local, self.remote) if self.rank == 0 else (self.local,):
            old = step - _KEEP32
            if (
                parent == self.local
                and old not in self._exports
                and not os.path.lexists(parent / f"step-{old:05d}")
            ):
                # A replacement SSD has no local copy of a pre-restart archive.
                continue
            preview = self.retention_preview(parent, step)
            where = "local" if parent == self.local else "archive"
            print(
                "RETENTION_DRY_RUN", where, preview["label"], "kept", sorted(preview["retained"]), flush=True
            )
            assert preview == self.retention_preview(parent, step)
            assert self._confirmed[step] == preview["retained"][step]
            _drop32(parent, preview["label"], preview)
            print("RETENTION_COMMIT", where, preview["label"], "kept", step - _KEEP32 + 1, step, flush=True)

    def retention_preview(self, parent, step):
        """Read-only eligibility report, including all retained archive receipts and exact targets."""
        assert self.rank in _LEAD32 and self.run == A14_RUN == _RUN32 and _valid_sha(self.signature)
        assert self.local == _LOCAL32 and self.remote == _REMOTE32
        assert parent == self.local or (parent == self.remote and self.rank == 0)
        _owned32(parent)
        assert type(step) is int and 20 + _KEEP32 < step <= 1000
        old = step - _KEEP32
        label = f"step-{old:05d}"
        d = parent / label
        assert d.resolve() == d and d.is_dir() and not os.path.lexists(parent / (label + ".retired"))
        held = {}
        for j in range(old + 1, step + 1):
            _, held[j] = _manifest32(self.remote / f"step-{j:05d}", self.signature, j, True)
            if j in self._confirmed:
                assert self._confirmed[j] == held[j]
        assert len(held) == _KEEP32
        if parent == self.remote:
            m, signature = _manifest32(d, self.signature, old, True)
            if old in self._confirmed:
                assert self._confirmed[old] == signature
            data = m["files"]
            hf = {"hf/" + n for n in _hf_names(d / "hf")}
            assert len(hf) == 42
            for i in range(32):
                part = json.loads(_regular(d / f"part-{i:02d}.json").read_bytes())
                names = {f"rank-{i:02d}.pt"} | (hf if i == 0 else set())
                assert part == {name: data[name] for name in names}
            expected = set(data) | {"VERIFIED", "COMMITTED.json"} | {f"part-{i:02d}.json" for i in range(32)}
            expected.update(f"verified-{i:02d}" for i in range(32))
        else:
            receipt, data = _meta(d, self.run, self.signature, old, cursor_after(old))
            signature = receipt["sha256"]
            if old in self._exports:
                assert self._exports[old] == receipt
            idx = range(self.rank, self.rank + 8)
            expected = set(data) | {_HF_MANIFEST, _HF_HASH, _HF_VERIFIED}
            for i in idx:
                desc = json.loads(_regular(d / f"rank-{i:02d}.pt.ready").read_bytes())
                assert desc == {"step": old, "rank": i, "cursor": cursor_after(old)}
                expected.update((f"rank-{i:02d}.pt", f"rank-{i:02d}.pt.ready"))
        inv = _inventory32(d, expected)
        assert all(inv["files"][n][2] == z for n, (z, _) in data.items())
        return dict(
            parent=str(parent),
            parent_id=_dir_id32(parent.lstat()),
            label=label,
            step=step,
            run=_RUN32,
            owner=self.rank,
            signature=self.signature,
            retained=held,
            candidate=signature,
            inventory=inv,
        )

    def check(self, finish=False):
        for j in self.jobs:
            if finish or j.done():
                u = j.result()
                if finish or u.done():
                    u.result()
        if finish:
            self.work.shutdown()
            self.net.shutdown()
