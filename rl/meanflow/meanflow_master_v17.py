"""Sharded float32 master parameters with stable GPU references during a streaming local commit."""

import random, torch
from torch.distributed.tensor import DTensor
import torch.distributed as dist


class MasterAdam:
    def __init__(self, params, **kw):
        views = [p.to_local() if isinstance(p, DTensor) else p for p in params]
        self.params = list(params)
        self.master = [
            torch.nn.Parameter(p.detach().float().clone() if p.dtype == torch.float32 else p.detach().float())
            for p in views
        ]
        assert all(p.dtype == torch.float32 for p in self.master)
        self.inner = torch.optim.AdamW(self.master, **kw, fused=self.master[0].is_cuda)
        self.param_groups = self.inner.param_groups
        self.local_writer = None

    def wait_for_snapshot(self):
        if self.local_writer is not None:
            self.local_writer.result()
            self.local_writer = None

    def zero_grad(self, set_to_none=True):
        assert set_to_none
        self.inner.zero_grad(set_to_none=True)
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.wait_for_snapshot()
        # FSDP may replace the sharded parameter's local storage in unshard/reshard.
        for p, m in zip(self.params, self.master, strict=True):
            if p.grad is not None:
                g = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
                assert g.shape == m.shape
                m.grad = g.detach().float()
                p.grad = None
        self.inner.step()
        self.refresh()

    @torch.no_grad()
    def refresh(self):
        dst = [p.to_local() if isinstance(p, DTensor) else p for p in self.params]
        torch._foreach_copy_(dst, self.master)

    def state_dict(self):
        result = self.inner.state_dict()
        states = {i: {"master": m.detach(), **result["state"].get(i, {})} for i, m in enumerate(self.master)}
        return dict(state=states, param_groups=result["param_groups"])

    @torch.no_grad()
    def load(self, snap):
        self.wait_for_snapshot()
        assert len(snap["state"]) == len(self.master)
        states = {}
        for i, (p, m) in enumerate(zip(self.params, self.master, strict=True)):
            slots = snap["state"][i]
            data = slots["master"][1]
            assert data.dtype == torch.float32 and data.shape == m.shape
            param = p.to_local() if isinstance(p, DTensor) else p
            if not torch.equal(data.to(dtype=param.dtype), param.cpu()):
                raise ValueError(("rounded master != published weight", i))
            m.copy_(data)
            if len(slots) == 1:
                continue
            assert set(slots) == {"master", "step", "exp_avg", "exp_avg_sq"}
            assert int(slots["step"][1]) == snap["step"]
            assert all(
                slots[k][1].dtype == torch.float32 and slots[k][1].shape == m.shape
                for k in ("exp_avg", "exp_avg_sq")
            )
            states[i] = {k: v[1] for k, v in slots.items() if k != "master"}
        assert states
        self.inner.load_state_dict(dict(state=states, param_groups=snap["param_groups"]))
        self.param_groups = self.inner.param_groups
        self.refresh()


def freeze_optimizer(optimizer, rank, step, cursor, run, signature):
    meta = optimizer.state_dict()
    result = {}
    for k, fields in meta["state"].items():
        result[k] = {n: (False, x.detach()) for n, x in fields.items()}
    # A single host read for all device step counters. State tensors must not
    # change before the serializer has acknowledged the local write.
    devices = [v["step"][1] for v in result.values() if "step" in v]
    assert devices and bool((torch.stack(devices) == step).all())
    assert all(set(v) in ({"master"}, {"master", "step", "exp_avg", "exp_avg_sq"}) for v in result.values())
    assert any("exp_avg" in slots for slots in result.values())
    return dict(
        format="master32.v1",
        state=result,
        param_groups=meta["param_groups"],
        rank=rank,
        step=step,
        cursor=cursor,
        signature=signature,
        run=run,
        rng=random.getstate(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        world=dist.get_world_size(),
    )


def restore_optimizer(optimizer, snapshot, rank, signature, verify=False):
    assert (
        snapshot["format"] == "master32.v1"
        and snapshot["rank"] == rank
        and snapshot["signature"] == signature
    )
    assert snapshot["world"] == dist.get_world_size()
    optimizer.load(snapshot)
    if verify:
        state = optimizer.state_dict()["state"]
        assert set(state) == set(snapshot["state"])
        for key, slots in state.items():
            assert set(slots) == set(snapshot["state"][key])
            for name, x in slots.items():
                assert torch.equal(x.cpu(), snapshot["state"][key][name][1]), (key, name)
    random.setstate(snapshot["rng"])
    torch.set_rng_state(snapshot["torch_rng"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(snapshot["cuda_rng"])
    return snapshot["step"], snapshot["cursor"]
