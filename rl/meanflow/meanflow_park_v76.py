"""Quiescent FSDP2/EP4 actor parking. This module never performs a collective.

Use only after reshard, zero_grad(set_to_none=True), and checkpoint submission.
The caller must exclude forward/backward, checkpoint readers, CUDA graphs and
any other storage users until restore returns successfully on every rank.
During that interval Tensor objects are metadata only. Do not touch their data.
"""

import gc
import hashlib
from pathlib import Path
import resource
import threading
import time

import torch
from torch.distributed.tensor import DTensor, Shard

if not __debug__:
    raise RuntimeError("A14 parking requires checks enabled")

_ACTIVE = None
_LOCK = threading.RLock()
_VALIDATED = False
_CHUNK = 16 << 20
_KEYS = ("actor", "master", "exp_avg", "exp_avg_sq", "step")


class ParkError(RuntimeError):
    """If handle is not None, its CPU bytes are still live. Retry restore only."""

    def __init__(self, message, handle=None):
        super().__init__(message)
        self.handle = handle


class _Block:
    __slots__ = ("storage", "size", "host", "ranges")

    def __init__(self, storage):
        self.storage = storage
        self.size = storage.nbytes()
        self.host = None
        self.ranges = []


class _Handle:
    __slots__ = (
        "opt",
        "trainable",
        "device",
        "records",
        "parts",
        "stats",
        "digest",
        "verify",
        "automatic",
        "refs",
    )

    def __init__(self, opt, trainable, device, verify, automatic):
        self.opt = opt
        self.trainable = trainable
        self.device = device
        self.records = None
        self.refs = []
        self.parts = {}
        self.stats = {"phase": "preflight", "device": str(device), "verify": verify}
        self.digest = None
        self.verify = verify
        self.automatic = automatic


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _runtime():
    _require(
        torch.distributed.is_initialized() and torch.distributed.get_world_size() == 32,
        "expected the A14 actor world",
    )
    rank = torch.distributed.get_rank()
    dev = torch.cuda.current_device()
    _require(dev == rank % 8 and torch.cuda.device_count() == 8, "wrong actor device")
    _require(not torch.cuda.is_current_stream_capturing(), "CUDA graph capture in progress")
    return torch.device("cuda", dev)


def _sync(device, release=False):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        if release:
            gc.collect()
            torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        return dict(
            free_bytes=free,
            total_bytes=total,
            allocated_bytes=torch.cuda.memory_allocated(device),
            reserved_bytes=torch.cuda.memory_reserved(device),
        )
    return {}


def _host_space(memavailable, limit, current, stat, bytes_needed):
    """Account for this node's eight simultaneous parks. File-backed caches
    are reclaimable except shmem, unevictable and outstanding dirty pages."""
    _require(memavailable > 0 and current >= 0 and bytes_needed > 0, "invalid host memory accounting")
    file = max(0, min(stat.get("file", 0), stat.get("inactive_file", 0) + stat.get("active_file", 0)))
    reclaim = max(
        0, file - sum(stat.get(k, 0) for k in ("shmem", "unevictable", "file_dirty", "file_writeback"))
    )
    available = (
        min(memavailable, max(0, limit - max(0, current - reclaim))) if limit is not None else memavailable
    )
    need = 8 * (bytes_needed + _CHUNK)
    # Keep headroom for the CPU allocator and the eight active Python runtimes.
    reserve = max(8 << 30, need // 10)
    if available < need + reserve:
        raise MemoryError(("insufficient host memory for eight actor shards", available, need, reserve))
    return dict(
        mem_available=memavailable,
        cgroup_limit=limit,
        cgroup_current=current,
        clean_file_bytes=reclaim,
        usable_bytes=available,
        node_required_bytes=need,
        reserve_bytes=reserve,
    )


def _capacity(size):
    def kb(f, key):
        return 1024 * int(
            next(s.split()[1] for s in Path(f).read_text().splitlines() if s.startswith(key + ":"))
        )

    cg = Path("/sys/fs/cgroup")
    limit = (cg / "memory.max").read_text().strip()
    current = int((cg / "memory.current").read_text())
    counters = {k: int(v) for k, v in (s.split() for s in (cg / "memory.stat").read_text().splitlines())}
    result = _host_space(
        kb("/proc/meminfo", "MemAvailable"), None if limit == "max" else int(limit), current, counters, size
    )
    bound = resource.getrlimit(resource.RLIMIT_AS)[0]
    if bound != resource.RLIM_INFINITY and bound - kb("/proc/self/status", "VmSize") < size + _CHUNK:
        raise MemoryError("per-process address space limit")
    return result


def _tensor_meta(t):
    return (
        id(t),
        t.dtype,
        t.device,
        tuple(t.shape),
        tuple(t.stride()),
        t.storage_offset(),
        t.requires_grad,
        t._version,
    )


def _catalog(h, initial):
    """Only read tensor metadata here. A parked view may describe more bytes
    than its temporarily empty storage. Never materialize such a view."""
    opt = h.opt
    params = opt.params
    master = opt.master
    groups = opt.inner.param_groups
    state = opt.inner.state
    _require(opt.local_writer is None, "optimizer snapshot still reading storage")
    _require(
        isinstance(h.trainable, dict) and len(h.trainable) == len(params) == len(master) == 1304,
        "unexpected actor/master count",
    )
    _require(
        len(state) == 1274 and len(groups) == 1 and groups is opt.param_groups, "unexpected optimizer layout"
    )
    _require(
        len({id(t) for t in params}) == len(params) and len({id(t) for t in master}) == len(master),
        "duplicate Parameter object",
    )
    _require({id(t) for t in state} <= {id(t) for t in master}, "foreign Adam state")
    group = groups[0]
    _require(
        len(group["params"]) == len(master) and all(a is b for a, b in zip(group["params"], master)),
        "master parameter order changed",
    )
    _require(h.device.type != "cuda" or group.get("fused") is True, "expected fused MasterAdam")
    config = tuple(sorted((k, repr(v)) for k, v in group.items() if k != "params"))
    if initial:
        h.refs.extend((opt.inner, params, master, state, groups, group, group["params"]))
    records = [
        (
            id(opt),
            id(h.trainable),
            id(opt.inner),
            id(params),
            id(master),
            id(state),
            id(groups),
            id(group),
            id(group["params"]),
            config,
        )
    ]
    logical = dict.fromkeys(_KEYS, 0)
    count = dict.fromkeys(_KEYS, 0)
    empty = 0
    refs = set()

    def add(role, t, dtype):
        _require(
            type(t) in (torch.Tensor, torch.nn.Parameter) and t.dtype == dtype and t.device == h.device,
            "unexpected " + role + " dtype, device or wrapper",
        )
        _require(
            t.layout == torch.strided and t.is_contiguous() and not t.is_conj() and not t.is_neg(),
            "unsupported " + role + " layout",
        )
        _require(not (t.is_leaf or t.retains_grad) or t.grad is None, "stale " + role + " gradient")
        s = t.untyped_storage()
        key = int(s._cdata)
        refs.add(key)
        if initial and key not in h.parts:
            _require(
                s.device == h.device and (not s.nbytes() or s.resizable()), "non-resizable or foreign storage"
            )
            h.parts[key] = _Block(s)
        _require(key in h.parts, "tensor storage was replaced")
        block = h.parts[key]
        lo = t.storage_offset() * t.element_size()
        length = t.numel() * t.element_size()
        _require(0 <= lo <= lo + length <= block.size, "view outside its original allocation")
        if initial:
            h.refs.append(t)
            block.ranges.append((lo, lo + length, role))
        records.append((role, key, _tensor_meta(t)))
        logical[role] += length
        count[role] += 1

    for (name, p), expected, w in zip(h.trainable.items(), params, master, strict=True):
        _require(
            isinstance(name, str)
            and name
            and p is expected
            and isinstance(p, DTensor)
            and isinstance(p, torch.nn.Parameter)
            and p.is_leaf
            and p.requires_grad
            and p.grad is None,
            "actor identity, reshard or gradient mismatch",
        )
        _require(
            p.placements == (Shard(0),) and p.dtype == torch.bfloat16 and p.device == h.device,
            "unexpected FSDP placement",
        )
        # The native local tensor may be a narrow view into a padded flat
        # allocation. Preserve every byte of that allocation, even for zero rows.
        local = p._local_tensor
        if initial:
            h.refs.extend((p, p._spec, p.device_mesh))
        records.append((name, id(p._spec), id(p.device_mesh), _tensor_meta(p)))
        add("actor", local, torch.bfloat16)
        empty += int(not local.numel())
        _require(
            type(w) is torch.nn.Parameter and w.is_leaf and w.requires_grad and w.shape == local.shape,
            "wrong local FP32 master",
        )
        add("master", w, torch.float32)
        values = state.get(w)
        if values is None:
            continue
        _require(
            type(values) is dict and set(values) == {"step", "exp_avg", "exp_avg_sq"}, "incomplete Adam state"
        )
        if initial:
            h.refs.append(values)
        records.append(("adam", id(values)))
        for k in ("exp_avg", "exp_avg_sq", "step"):
            t = values[k]
            _require(
                not t.requires_grad and (t.shape == () if k == "step" else t.shape == w.shape),
                "wrong Adam " + k + " shape",
            )
            add(k, t, torch.float32)
    _require(
        count == dict(actor=1304, master=1304, exp_avg=1274, exp_avg_sq=1274, step=1274),
        "missing optimizer states",
    )
    _require(refs == set(h.parts), "storage membership changed")
    if not initial:
        _require(records == h.records, "actor, optimizer or tensor metadata changed during park")
        return
    h.records = records
    slots = sorted((b.storage.data_ptr(), b.size) for b in h.parts.values() if b.size)
    _require(
        slots and slots[0][0] > 0 and all(a + n <= b for (a, n), (b, _) in zip(slots, slots[1:])),
        "distinct StorageImpl objects overlap",
    )
    # Repeated local aliases within a role, padding and non-overlapping
    # cross-role flat storage all survive. Cross-role overlaps are unsafe.
    union = 0
    for b in h.parts.values():
        end = 0
        last = None
        for lo, hi, role in sorted(b.ranges):
            if lo == hi:
                continue
            _require(lo >= end or role == last, "overlapping model and optimizer views")
            union += max(0, hi - max(end, lo))
            end = max(end, hi)
            last = role
    actual = sum(b.size for b in h.parts.values())
    h.stats.update(
        logical_bytes=logical,
        counts=count,
        storage_bytes=actual,
        storages=len(h.parts),
        nonempty_storages=len(slots),
        shared_storages=sum(len(b.ranges) > 1 for b in h.parts.values()),
        empty_shards=empty,
        padding_bytes=actual - union,
        alias_bytes=sum(logical.values()) - union,
    )


def _source(block):
    _require(block.size > 0 and block.storage.nbytes() == block.size, "invalid storage length")
    return torch.empty(0, dtype=torch.uint8, device=block.storage.device).set_(
        block.storage, 0, (block.size,), (1,)
    )


def _hash(h):
    digest = hashlib.sha256()
    for b in h.parts.values():
        if not b.size:
            continue
        _require(b.host is not None and b.host.numel() == b.size, "missing CPU storage")
        digest.update(b.size.to_bytes(8, "little"))
        digest.update(memoryview(b.host.numpy()))
    return digest.hexdigest()


def _backup(h):
    # Synchronous untyped byte copies, including NaN payloads and all padding.
    # Never allocate pinned copies of a complete multi-GiB rank.
    for b in h.parts.values():
        if not b.size:
            continue
        b.host = torch.empty(b.size, dtype=torch.uint8, device="cpu", pin_memory=False)
        b.host.copy_(_source(b), non_blocking=False)
    if h.verify:
        h.digest = _hash(h)
        h.stats["backup_sha256"] = h.digest


def _verify_bytes(h):
    size = min(_CHUNK, max(b.size for b in h.parts.values()))
    scratch = torch.empty(size, device="cpu", dtype=torch.uint8, pin_memory=False)
    checked = 0
    for b in h.parts.values():
        if not b.size:
            continue
        source = _source(b)
        for lo in range(0, b.size, size):
            count = min(b.size - lo, size)
            chunk = scratch[:count]
            chunk.copy_(source[lo : lo + count], non_blocking=False)
            _require(torch.equal(chunk, b.host[lo : lo + count]), "byte-for-byte restoration failed")
            checked += count
    _require(checked == h.stats["storage_bytes"], "incomplete byte verification")
    return checked


def _resize(block, size):
    block.storage.resize_(size)


def _copy_back(block):
    _source(block).copy_(block.host, non_blocking=False)


def _release(h):
    for b in h.parts.values():
        if b.size:
            _require(b.host is not None and b.host.numel() == b.size, "incomplete backup")
            _resize(b, 0)
    _require(
        all(b.storage.nbytes() == 0 and b.storage.data_ptr() == 0 for b in h.parts.values()),
        "a live training storage remained on the device",
    )


def _recover(h, rollback):
    global _ACTIVE, _VALIDATED
    start = time.monotonic()
    _catalog(h, False)
    free = _sync(h.device, True)
    missing = 0
    for b in h.parts.values():
        current = b.storage.nbytes()
        _require(current in (0, b.size), "storage resized by another owner")
        if current == 0:
            missing += b.size
    if free and free["free_bytes"] < missing:
        raise MemoryError(("insufficient device memory", free["free_bytes"], missing))
    if h.verify:
        _require(h.digest == _hash(h), "CPU backup changed while parked")
    # Allocate all destinations before copying. An allocation error leaves the
    # complete CPU backup authoritative. A retry may reuse partial allocations.
    for b in h.parts.values():
        if b.size and b.storage.nbytes() == 0:
            _resize(b, b.size)
        _require(b.storage.nbytes() == b.size, "storage allocation failed")
    for b in h.parts.values():
        if b.size:
            _copy_back(b)
    after = _sync(h.device)
    _catalog(h, False)
    checked = _verify_bytes(h) if (h.verify or rollback) else 0
    h.stats.update(
        phase="rolled_back" if rollback else "restored",
        after_restore=after,
        verified_bytes=checked,
        restored_bytes=sum(b.size for b in h.parts.values()),
        restore_s=time.monotonic() - start,
    )
    if h.automatic and h.verify and not rollback:
        _VALIDATED = True
    _ACTIVE = None
    h.parts.clear()
    h.refs.clear()
    h.records = None
    h.opt = h.trainable = None
    return dict(h.stats)


def _validate_active(handle):
    _require(isinstance(handle, _Handle) and _ACTIVE is handle, "inactive park handle")
    _require(handle.stats["phase"] in ("parked", "recoverable"), "wrong park state")


@torch.no_grad()
def park(opt, trainable, *, verify=None):
    """Park full local allocations, retaining the live Parameter and storage IDs.

    First ordinary park/restore verifies exact bytes. Explicit verify=True
    requests that verification on any additional round trip.
    """
    global _ACTIVE
    with _LOCK:
        _require(_ACTIVE is None, "another park is active")
        _require(verify is None or type(verify) is bool, "invalid verification option")
        start = time.monotonic()
        opt.wait_for_snapshot()
        h = _Handle(opt, trainable, _runtime(), not _VALIDATED or bool(verify), verify is None)
        h.stats["before"] = _sync(h.device)
        _catalog(h, True)
        h.stats["capacity"] = _capacity(h.stats["storage_bytes"])
        try:
            _backup(h)
            _sync(h.device)
            _catalog(h, False)
        except BaseException:
            # At this point no device storage has been changed.
            for b in h.parts.values():
                b.host = None
            raise
        h.stats["backup_s"] = time.monotonic() - start
        _ACTIVE = h
        try:
            _release(h)
            after = _sync(h.device, True)
            _catalog(h, False)
            if after:
                h.stats["allocated_drop_bytes"] = (
                    h.stats["before"]["allocated_bytes"] - after["allocated_bytes"]
                )
            h.stats.update(
                phase="parked",
                after_park=after,
                parked_bytes=h.stats["storage_bytes"],
                park_s=time.monotonic() - start,
            )
            return h
        except BaseException as exc:
            h.stats["phase"] = "recoverable"
            try:
                _recover(h, True)
            except BaseException as rollback:
                raise ParkError(
                    "park failed and rollback is incomplete; CPU backup retained", h
                ) from rollback
            raise ParkError("park failed; original storages restored and checked") from exc


@torch.no_grad()
def restore(opt, trainable, handle):
    """Retry with the same handle after a recoverable allocation/copy failure."""
    with _LOCK:
        _validate_active(handle)
        _require(opt is handle.opt and trainable is handle.trainable, "wrong park owner")
        try:
            opt.wait_for_snapshot()
            return _recover(handle, False)
        except BaseException as exc:
            handle.stats["phase"] = "recoverable"
            raise ParkError(
                "restore incomplete; do not train, retry restore with the retained handle", handle
            ) from exc


@torch.no_grad()
def bind_snapshot(handle, snap):
    """Return a read-only-by-contract CPU view of a native frozen snapshot.

    Freeze before park. Submit the returned snapshot only, and acknowledge
    the local write before restore. CPU data is shared with the live backup.
    """
    with _LOCK:
        _validate_active(handle)
        h = handle
        _require(h.stats["phase"] == "parked", "snapshot requires a complete park")
        _catalog(h, False)
        _require(
            snap["format"] == "master32.v1" and snap["world"] == 32 and type(snap["step"]) is int,
            "not a native thirty-two-rank optimizer snapshot",
        )
        _require(
            list(snap["state"]) == list(range(1304))
            and len(snap["param_groups"]) == 1
            and snap["param_groups"][0]["params"] == list(range(1304)),
            "parameter index mismatch",
        )
        if h.device.type == "cuda":
            _require(snap["rank"] == torch.distributed.get_rank(), "foreign snapshot rank")
        opt = h.opt
        group = opt.param_groups[0]
        _require(
            {k: v for k, v in group.items() if k != "params"}
            == {k: v for k, v in snap["param_groups"][0].items() if k != "params"},
            "frozen group mismatch",
        )
        state = {}
        steps = []
        for i, slots in snap["state"].items():
            master = opt.master[i]
            live = {"master": master, **opt.inner.state.get(master, {})}
            _require(set(slots) == set(live), "frozen slot mismatch")
            mapped = {}
            for name, pair in slots.items():
                _require(type(pair) is tuple and len(pair) == 2 and pair[0] is False, "invalid slot flag")
                x = pair[1]
                target = live[name]
                _require(
                    type(x) is torch.Tensor
                    and not x.requires_grad
                    and x.dtype == target.dtype == torch.float32
                    and x.device == target.device == h.device
                    and x.layout == torch.strided
                    and x.shape == target.shape
                    and x.stride() == target.stride()
                    and x.storage_offset() == target.storage_offset()
                    and x._version == target._version,
                    "foreign snapshot tensor metadata",
                )
                key = int(x.untyped_storage()._cdata)
                _require(key == int(target.untyped_storage()._cdata), "foreign snapshot storage")
                b = h.parts[key]
                _require(b.storage.nbytes() == 0, "state was not parked")
                if b.host is None:
                    _require(b.size == 0, "missing parked state")
                    b.host = torch.empty(0, device="cpu", dtype=torch.uint8)
                _require(
                    b.host.numel() == b.size
                    and b.size % 4 == 0
                    and (x.storage_offset() + x.numel()) * 4 <= b.size,
                    "invalid CPU state layout",
                )
                dst = torch.empty(0, dtype=x.dtype, device="cpu")
                dst.set_(b.host.untyped_storage(), x.storage_offset(), x.shape, x.stride())
                _require(
                    dst.untyped_storage()._cdata == b.host.untyped_storage()._cdata,
                    "state copy instead of view",
                )
                mapped[name] = (False, dst)
                if name == "step":
                    steps.append(dst)
            state[i] = mapped
        _require(
            len(steps) == 1274 and bool((torch.stack(steps) == snap["step"]).all()), "wrong snapshot counter"
        )
        result = dict(snap)
        result["state"] = state
        h.stats["bound_snapshot_step"] = snap["step"]
        return result


def dry_roundtrip(opt, trainable):
    """Perform a genuine destructive-on-device round trip at a quiescent boundary.
    No model update is made. Caller must coordinate peers externally.
    """
    handle = park(opt, trainable, verify=True)
    return restore(opt, trainable, handle)
