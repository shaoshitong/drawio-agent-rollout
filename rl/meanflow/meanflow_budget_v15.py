"""Reusable fixed 512 MiB pinned activation pages. One active graph per rank."""

from contextlib import nullcontext
from pathlib import Path
import torch
from torch.autograd.graph import saved_tensors_hooks


class HostPool:
    # Model runs each forward and its entire backward on the same stream.
    # In-order reuse after backward does not require a host/device fence.
    def __init__(self):
        self.pages = []
        self.stream = None
        self.epoch = 0

    def offload(self, n):
        if n <= 24576:
            return nullcontext()
        assert n <= 98304
        self.epoch += 1
        epoch = self.epoch
        stream = torch.cuda.current_stream()
        if self.stream is None:
            self.stream = stream
        if stream != self.stream:
            raise RuntimeError("Changed activation stream")
        page = 0
        rows = 32768

        def pack(t):
            nonlocal page
            if not (t.is_cuda and t.ndim == 3 and t.shape == (1, n, 8192)):
                return t.detach()
            if t.dtype != torch.bfloat16 or t.device != stream.device:
                raise RuntimeError(("Unexpected residual", t.shape, t.dtype, t.device, stream.device))
            parts = []
            for x in t.split(rows, dim=1):
                if page == len(self.pages):
                    if page >= 144:
                        raise MemoryError("Pinned pool exceeded 72 GiB per rank")
                    self.pages.append(
                        torch.empty((1, rows, 8192), dtype=t.dtype, device="cpu", pin_memory=True)
                    )
                y = self.pages[page][:, : x.shape[1]]
                page += 1
                y.copy_(x, non_blocking=True)
                parts.append(y)
            return tuple(parts)

        def unpack(p):
            if not isinstance(p, tuple):
                return p
            if epoch != self.epoch or torch.cuda.current_stream() != stream:
                raise RuntimeError("Overlapping activation lifetimes or changed backward stream")
            out = torch.empty((1, n, 8192), device=stream.device, dtype=p[0].dtype)
            for dest, src in zip(out.split(rows, dim=1), p, strict=True):
                dest.copy_(src, non_blocking=True)
            return out

        return saved_tensors_hooks(pack, unpack)


pool = HostPool()
offload = pool.offload


def host_status():
    # At save/diagnostic boundaries only. The file cache can be reclaimed.
    cg = Path("/sys/fs/cgroup")
    stat = {k: int(v) for k, v in (x.split() for x in (cg / "memory.stat").read_text().splitlines())}
    report = {
        k: stat.get(k, 0)
        for k in (
            "anon",
            "shmem",
            "kernel",
            "file",
            "unevictable",
            "file_dirty",
            "file_writeback",
            "slab_reclaimable",
        )
    }
    report["current"] = int((cg / "memory.current").read_text())
    report["limit"] = int((cg / "memory.max").read_text())
    report["pages"] = len(pool.pages)
    report["pinned"] = torch.cuda.memory.host_memory_stats().get("allocated_bytes.current", 0)
    return report
