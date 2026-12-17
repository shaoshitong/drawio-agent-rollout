"""A14 synchronous actor-to-engine handoff. No model files or inference process control.

The external training WORLD remains 32 throughout. Only the eight senders join
an additional loopback group. The phase owner keeps sampling closed until all
target versions and engine checksums have been independently verified.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time
import uuid

from meanflow_transport import Loopback
import torch
import torch.distributed as dist

import meanflow_bus_v18 as bus
import meanflow_pack as pack

WORLD = 32
EP = 4
SENDERS = (0, 4, 8, 12, 16, 20, 24, 28)
from meanflow_runtime import ports, directory

WAVES = (((4, 12, 20, 28), ports()[0]), ((0, 8, 16, 24), ports()[1]))
PARAMS = 1304
ELEMENTS = 35_484_178_288
KEY = directory("auth_file")
TARGET = 1 << 30
GPU_RESERVE = 2 << 30
HOST_RESERVE = 16 << 30
_TIMEOUT = datetime.timedelta(seconds=300)
_LAST = {}


class LinkError(RuntimeError):
    """No new batch may be admitted when a link fails."""


def _require(ok, message):
    if not ok:
        raise LinkError(message)


def _boundary(rank, ctrl, phase, fn, report=lambda _: None):
    """Only bounded control data crosses Gloo. Local exceptions reach every rank."""
    value = summary = error = None
    try:
        value = fn()
        summary = report(value)
    except Exception as exc:
        # Native HTTP errors can include response bodies. Never echo those,
        # the Authorization value, training data, or entire tensor reprs.
        error = type(exc).__name__
        if isinstance(exc, LinkError):
            error += " " + str(exc)[:320]
        elif isinstance(exc, OSError):
            error += " errno=" + str(exc.errno)
    results = [None] * WORLD
    dist.all_gather_object(results, (rank, phase, error, summary), group=ctrl)
    failed = [(i, e) for i, (r, p, e, _) in enumerate(results) if r != i or p != phase or e is not None]
    if failed:
        raise LinkError(f"{phase}: failed or divergent participants {failed}")
    return value, [item[3] for item in results]


def _device(rank):
    _require(type(rank) is int and 0 <= rank < WORLD and rank == dist.get_rank(), "invalid world rank")
    _require(dist.get_world_size() == WORLD and dist.get_backend() == "nccl", "invalid training group")
    _require(dist.group.WORLD.bound_device_id is None, "unexpected eager parent communicator")
    _require(
        os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
        and int(os.environ["LOCAL_RANK"]) == rank % 8
        and int(os.environ["RANK"]) == rank
        and os.environ["WORLD_SIZE"] == "32",
        "unexpected actor device mapping",
    )
    _require(
        torch.cuda.device_count() == 8 and torch.cuda.current_device() == rank % 8, "wrong current device"
    )
    return torch.device("cuda", rank % 8)


def _entry(rank, ctrl):
    _require(
        __debug__ and ctrl is not None and dist.get_backend(ctrl) == "gloo", "Gloo control group required"
    )
    _require(dist.get_world_size(ctrl) == WORLD and dist.get_rank(ctrl) == rank, "wrong control membership")
    device = _device(rank)
    torch.cuda.synchronize(device)
    return device


def _headroom(available, limit, current, stats):
    # The two SSD writers can fill most of memory.current with clean file
    # cache. Exclude tmpfs, dirty pages, writeback and locked pages.
    if limit == "max":
        return available
    cap = int(limit)
    file = stats["file"]
    if "active_file" in stats and "inactive_file" in stats:
        file = min(file, stats["active_file"] + stats["inactive_file"])
    clean = max(
        0, file - sum(stats.get(k, 0) for k in ("shmem", "file_dirty", "file_writeback", "unevictable"))
    )
    return min(available, max(0, cap - current + min(current, clean)))


def _host_room():
    mem = Path("/proc/meminfo").read_text().splitlines()
    available = int(next(x.split()[1] for x in mem if x.startswith("MemAvailable:"))) * 1024
    cg = Path("/sys/fs/cgroup")
    stats = dict((k, int(v)) for k, v in (x.split() for x in (cg / "memory.stat").read_text().splitlines()))
    return _headroom(
        available, (cg / "memory.max").read_text().strip(), int((cg / "memory.current").read_text()), stats
    )


def _prepare(rank, ctrl, params, plans):
    device = _entry(rank, ctrl)
    _require(len(params) == PARAMS and len(plans) > 0, "actor key count")
    # Two independent BF16 senders per host, plus the previous conservative half of
    # actor BF16 + FP32 master + two FP32 Adam states in the following park.
    if rank in (0, 8, 16, 24):
        room = _host_room()
        need = 11 * ELEMENTS + HOST_RESERVE
        _require(room >= need, f"host available {room} < {need}")
    keys = []
    layouts = []
    elements = 0
    for fields, size in plans:
        names = [f.key for f in fields]
        _require(names and type(size) is int and size > 0, "empty actor bucket")
        spec = {f.key: (f.shape, "BF16") for f in fields}
        expected, width = pack.layout(spec, names, WORLD, EP)
        _require(fields == expected and size == width, "changed EP4 plan")
        for f in fields:
            x = pack.local_view(params[f.key], f, rank)
            _require(x.device == device, "wrong shard device")
            elements += math.prod(f.shape)
        keys.extend(names)
        layouts.append((size, [(f.key, f.shape) for f in fields]))
    _require(keys == sorted(params) and elements == ELEMENTS, "unexpected actor layout")
    signature = hashlib.sha256(json.dumps(layouts, separators=(",", ":")).encode()).hexdigest()
    return device, signature


def _prepare_bucket(params, fields, size, device):
    shard = torch.zeros(size, dtype=torch.bfloat16, device=device)
    for f in fields:
        t = params[f.key].to_local().detach()
        shard.narrow(0, f.offset, t.numel()).view_as(t).copy_(t)
    full = torch.empty(size * WORLD, dtype=shard.dtype, device=device)
    # Agree allocations and packing before entering a data collective.
    torch.cuda.current_stream().synchronize()
    return shard, full


def _collect_bucket(rank, fields, size, pair, staged):
    shard, full = pair
    work = dist.all_gather_into_tensor(full, shard, async_op=True)
    _require(work.wait(timeout=_TIMEOUT) is not False, "training gather timed out")
    if rank in SENDERS:
        for key, t in pack.reconstruct(full.view(WORLD, size), fields):
            _require(
                key not in staged and t.dtype == torch.bfloat16 and t.is_contiguous(), "bad reconstruction"
            )
            # A blocking copy uses pageable host storage instead of keeping
            # a second 66 GiB pinned allocator cache alive on each sender.
            staged[key] = t.to("cpu", non_blocking=False)
    torch.cuda.current_stream().synchronize()


def _digest(staged):
    """Length-framed ordered metadata + exact little-endian BF16 bytes, no FP32 conversion."""
    _require(
        type(staged) is dict and len(staged) == PARAMS and list(staged) == sorted(staged), "stage key order"
    )
    h = hashlib.sha256(b"meanflow.actor.bf16.v1\0")
    total = 0
    for name, t in staged.items():
        _require(
            t.device.type == "cpu"
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.numel() > 0
            and not t.requires_grad,
            "noncanonical CPU tensor",
        )
        header = json.dumps([name, "BF16", list(t.shape)], separators=(",", ":")).encode()
        h.update(len(header).to_bytes(8, "little"))
        h.update(header)
        raw = memoryview(t.view(torch.uint8).reshape(-1).numpy())
        _require(raw.nbytes == 2 * t.numel(), "unexpected BF16 payload")
        h.update(raw)
        total += raw.nbytes
    _require(total == 2 * ELEMENTS, "wrong payload size")
    return h.hexdigest()


def _common(peers, owners):
    _require(all((v is not None) == (i in owners) for i, v in enumerate(peers)), "participant set")
    value = peers[owners[0]]
    _require(all(peers[i] == value for i in owners), "divergent actor copies or versions")
    return value


@torch.no_grad()
def stage(rank, trainable, plans, ctrl):
    """Reconstruct while inference is asleep. Each sender owns one CPU dict."""
    started = time.monotonic()
    _LAST.pop(rank, None)
    (device, _), layouts = _boundary(
        rank, ctrl, "stage.layout", lambda: _prepare(rank, ctrl, trainable, plans), lambda v: v[1]
    )
    _common(layouts, range(WORLD))
    staged = {}
    for j, (fields, size) in enumerate(plans):
        pair, _ = _boundary(
            rank, ctrl, ("stage.pack", j), lambda: _prepare_bucket(trainable, fields, size, device)
        )
        _boundary(
            rank,
            ctrl,
            ("stage.gather", j),
            lambda pair=pair: _collect_bucket(rank, fields, size, pair, staged),
        )
        del pair
    gathered = time.monotonic()
    _, digests = _boundary(
        rank, ctrl, "stage.digest", lambda: _digest(staged) if rank in SENDERS else None, lambda x: x
    )
    digest = _common(digests, SENDERS)

    def done():
        if rank == 0:
            print(
                "LINK_STAGED",
                PARAMS,
                2 * ELEMENTS,
                digest,
                "gather",
                round(gathered - started, 3),
                "hash",
                round(time.monotonic() - gathered, 3),
                flush=True,
            )

    _boundary(rank, ctrl, "stage.done", done)
    _LAST[rank] = (id(staged), digest)
    return staged, digest


def _auth():
    _require(KEY.resolve(strict=True) == KEY, "noncanonical engine credential path")
    with KEY.open("rb") as f:
        st = os.fstat(f.fileno())
        _require(
            stat.S_ISREG(st.st_mode)
            and stat.S_IMODE(st.st_mode) == 0o600
            and st.st_uid == os.geteuid()
            and st.st_size == 48
            and os.path.samestat(st, KEY.lstat()),
            "wrong credential owner or mode",
        )
        b = f.read(49)
    _require(re.fullmatch(rb"[0-9a-f]{48}", b) is not None, "invalid engine credential")
    return b.decode("ascii")


class _Lane(bus.Transfer):
    """Use the native five-member protocol on a *different* physical GPU from each TP receiver."""

    def __init__(self, rank, port, ctrl):
        _require((rank, port) in {(r, p) for senders, p in WAVES for r in senders}, "non-crossing lane")
        _device(rank)
        token = _auth()
        self.url = f"http://127.0.0.1:{port}"
        self.http = Loopback()
        self.http.headers["Authorization"] = "Bearer " + token
        self.name = "meanflow_" + uuid.uuid4().hex
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="meanflow_link")
        self.ctrl = ctrl
        self.group = self.store = None
        self.requested = False
        try:
            self.store = bus.loopback_store(5)
            body = dict(
                master_address="127.0.0.1",
                master_port=self.store.port,
                rank_offset=1,
                world_size=5,
                group_name=self.name,
                backend="nccl",
            )
            future = self.pool.submit(self.post, "init_weights_update_group", body)
            self.requested = True
            self.group = bus.create_group(self.store, self.name, 5)
            future.result(timeout=225)
            # The native group has its own rank zero. Never translate the
            # external actor's global rank into this independent group.
            _require(
                self.group is not dist.group.WORLD
                and self.group is not ctrl
                and self.group.rank() == 0
                and self.group.size() == 5
                and dist.get_backend(self.group) == "nccl",
                "invalid engine communicator",
            )
        except Exception:
            self.close()
            raise

    def close(self):
        # Also tear down the sender when the receiver rejects cleanup. This
        # must never pass None or the FSDP group to destroy_process_group.
        try:
            self.pool.shutdown(wait=True, cancel_futures=True)
            if self.requested:
                self.requested = False
                self.post("destroy_weights_update_group", dict(group_name=self.name))
        finally:
            try:
                if (
                    self.group is not None
                    and self.group is not dist.group.WORLD
                    and self.group is not self.ctrl
                ):
                    group, self.group = self.group, None
                    dist.destroy_process_group(group)
            finally:
                self.http.close()
                self.store = None


def _inventory(rank, ctrl, staged, version):
    device = _entry(rank, ctrl)
    _require(
        type(version) is str and re.fullmatch(r"[A-Za-z0-9_.-]{1,180}-[0-9]+", version),
        "invalid policy version",
    )
    identity, digest = _LAST.pop(rank)
    _require(type(staged) is dict and id(staged) == identity, "stage identity changed")
    if rank not in SENDERS:
        _require(not staged, "non-sender retained weights")
        return device, [], (version, digest)
    _auth()
    _require(_digest(staged) == digest, "staged weights changed")
    spec = {k: (tuple(t.shape), "BF16") for k, t in staged.items()}
    buckets = list(bus.buckets(spec, limit=TARGET))
    _require([name for keys in buckets for name in keys] == list(staged), "wrong bucket order")
    sizes = [sum(2 * staged[k].numel() for k in keys) for keys in buckets]
    # A single key may exceed the target size. The native API receives it
    # as a whole tensor, so budget that actual size on every involved GPU.
    return device, list(zip(buckets, sizes, strict=True)), (version, digest, max(sizes), len(buckets))


def _capacity(device, required, sending):
    free, total = torch.cuda.mem_get_info(device)
    if sending:
        available = int(
            total * torch.cuda.get_per_process_memory_fraction(device)
        ) - torch.cuda.memory_allocated(device)
        free = min(free, available)
    _require(free >= required + GPU_RESERVE, f"GPU available {free} < {required + GPU_RESERVE}")


def _fence(device, required=0, sending=False):
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    if required:
        _capacity(device, required, sending)


def _push(lane, device, staged, parts, version):
    for j, (names, nbytes) in enumerate(parts):
        _capacity(device, nbytes, True)
        items = [(name, staged[name].to(device, non_blocking=False)) for name in names]
        lane.send(items, version if j + 1 == len(parts) else None)
        torch.cuda.current_stream().synchronize()
        del items
        torch.cuda.empty_cache()


@torch.no_grad()
def deliver(rank, ctrl, staged, version):
    """Two ordered waves. A failed or partial publication is never admitted for rollout."""
    started = time.monotonic()
    (device, parts, _), reports = _boundary(
        rank, ctrl, "link.inventory", lambda: _inventory(rank, ctrl, staged, version), lambda x: x[2]
    )
    _require(all(v[:2] == reports[0][:2] for v in reports), "policy version or digest mismatch")
    _, digest, maximum, count = _common([v if i in SENDERS else None for i, v in enumerate(reports)], SENDERS)
    for owners, port in WAVES:
        active = rank in owners
        _boundary(rank, ctrl, ("link.fence", port), lambda: _fence(device, maximum, active))
        # Report init, begin and send separately. A sender cannot commit its
        # lane if another participant in this wave failed during transmission.
        opened = []

        def connect():
            if active:
                opened.append(_Lane(rank, port, ctrl))

        try:
            _boundary(rank, ctrl, ("link.open", port), connect)
            _boundary(rank, ctrl, ("link.begin", port), lambda: opened[0].begin() if active else None)
            _boundary(
                rank,
                ctrl,
                ("link.send", port),
                lambda: _push(opened[0], device, staged, parts, version) if active else None,
            )
            _boundary(
                rank, ctrl, ("link.commit", port), lambda: opened[0].commit(version) if active else None
            )
        finally:

            def finish():
                try:
                    if opened:
                        opened.pop().close()
                finally:
                    _fence(device)

            _boundary(rank, ctrl, ("link.closed", port), finish)

    def done():
        if rank == 0:
            print(
                "LINK_DELIVERED",
                version,
                digest,
                "buckets",
                count,
                "max_bytes",
                maximum,
                "seconds",
                round(time.monotonic() - started, 3),
                flush=True,
            )

    _boundary(rank, ctrl, "link.done", done)
