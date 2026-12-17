"""Single-communicator reconstruction of FSDP dim-0 shards, including EP experts."""

import math
from dataclasses import dataclass
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard


@dataclass(frozen=True)
class Layout:
    key: str
    shape: tuple
    groups: int
    replicas: int
    rows: int
    stride: int
    offset: int
    width: int

    def count(self, rank):
        return min(self.stride, max(0, self.rows - (rank // self.groups) * self.stride))


def layout(spec, keys, world, ep):
    fields = []
    offset = 0
    for k in keys:
        shape, dtype = spec[k]
        groups = ep if k.endswith((".experts.gate_up_proj", ".experts.down_proj")) else 1
        if dtype != "BF16" or not shape or shape[0] % groups or world % groups:
            raise ValueError((k, shape, dtype, world, groups))
        rows = shape[0] // groups
        replicas = world // groups
        stride = (rows + replicas - 1) // replicas
        width = stride * math.prod(shape[1:])
        fields.append(Layout(k, tuple(shape), groups, replicas, rows, stride, offset, width))
        offset += width
    return fields, offset


def local_view(p, f, rank):
    if not isinstance(p, DTensor) or p.placements != (Shard(0),):
        raise ValueError((f.key, "requires Shard(0)"))
    if p.device_mesh.size() != f.replicas or p.device_mesh.get_local_rank() != rank // f.groups:
        raise ValueError((f.key, "wrong rank order", rank))
    t = p.to_local().detach()
    expected = (f.count(rank), *f.shape[1:])
    if tuple(t.shape) != expected or t.dtype != torch.bfloat16:
        raise ValueError((f.key, t.shape, expected, t.dtype))
    return t


def reconstruct(data, fields):
    # The world rank is dp_rank * EP + ep_rank. Place each contiguous shard
    # at its original expert offset. Never include the padding in the result.
    result = []
    for f in fields:
        chunk = data.narrow(1, f.offset, f.width)
        order = chunk.view(f.replicas, f.groups, f.stride, *f.shape[1:])
        t = torch.empty(f.shape, dtype=data.dtype, device=data.device)
        view = t.view(f.groups, f.rows, *f.shape[1:])
        complete, tail = divmod(f.rows, f.stride)
        if complete:
            view[:, : complete * f.stride].view(f.groups, complete, f.stride, *f.shape[1:]).copy_(
                order[:complete].transpose(0, 1)
            )
        if tail:
            view[:, complete * f.stride :].copy_(order[complete, :, :tail])
        if tuple(t.shape) != f.shape or not t.is_contiguous():
            raise ValueError(f.key)
        result.append((f.key, t))
    return result


def plan(params, spec, parts, ep):
    world, rank = dist.get_world_size(), dist.get_rank()
    plans = []
    for keys in parts:
        fields, size = layout(spec, keys, world, ep)
        for f in fields:
            local_view(params[f.key], f, rank)
        plans.append((fields, size))
    if [f.key for fields, _ in plans for f in fields] != sorted(spec):
        raise ValueError("Missing, duplicate or reordered key")
    return plans


@torch.no_grad()
def gather(params, plans):
    world, rank = dist.get_world_size(), dist.get_rank()
    staged = []
    device = next(iter(params.values())).device
    for fields, size in plans:
        buf = torch.zeros(size, dtype=torch.bfloat16, device=device)
        for f in fields:
            t = params[f.key].to_local().detach()
            buf.narrow(0, f.offset, t.numel()).view_as(t).copy_(t)
        full = torch.empty(size * world, dtype=buf.dtype, device=device)
        dist.all_gather_into_tensor(full, buf)
        if rank == 0:
            staged.append(reconstruct(full.view(world, size), fields))
        del full, buf
    return staged
