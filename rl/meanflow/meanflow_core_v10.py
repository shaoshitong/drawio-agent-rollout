"""Expert-parallel actor blocks and fully sharded training utilities."""

from __future__ import annotations

import gc
import json
import math
import threading

_sampling = threading.local()
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from transformers import AutoModelForImageTextToText, AutoProcessor as AutoProcessor


# ---------------------------------------------------------------------------
# Differentiable EP=4 MoE Experts (distributed training)
# ---------------------------------------------------------------------------
class _GroupedMMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, inp: torch.Tensor, weight_nk: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        out = torch._grouped_mm(inp, weight_nk.transpose(1, 2), offs=offs)
        ctx.save_for_backward(inp, weight_nk, offs)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        inp, weight_nk, offs = ctx.saved_tensors
        grad_inp = torch._grouped_mm(grad_out, weight_nk, offs=offs)
        grad_w_kn = torch._grouped_mm(inp.t(), grad_out, offs=offs)
        grad_weight_nk = grad_w_kn.transpose(1, 2).contiguous()
        return grad_inp, grad_weight_nk, None


def grouped_linear(inp: torch.Tensor, weight_nk: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return _GroupedMMFn.apply(inp, weight_nk, offs)


class MeanFlowEPExperts(nn.Module):
    def __init__(
        self,
        orig_experts: nn.Module,
        ep_group: dist.ProcessGroup,
        ep_rank: int,
        ep_size: int,
    ) -> None:
        super().__init__()
        self.ep_group = ep_group
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.num_experts = int(orig_experts.num_experts)
        assert self.num_experts % ep_size == 0
        self.local_num_experts = self.num_experts // ep_size
        self.expert_start = ep_rank * self.local_num_experts
        self.expert_end = self.expert_start + self.local_num_experts
        self.act_fn = orig_experts.act_fn
        self.gate_up_proj = nn.Parameter(
            orig_experts.gate_up_proj.data[self.expert_start : self.expert_end].clone()
        )
        self.down_proj = nn.Parameter(
            orig_experts.down_proj.data[self.expert_start : self.expert_end].clone()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        device = hidden_states.device
        dtype = hidden_states.dtype
        num_tokens, hidden_dim = hidden_states.shape
        top_k = top_k_index.shape[1]

        flat_expert_ids = top_k_index.reshape(-1)
        flat_weights = top_k_weights.reshape(-1)
        flat_token_ids = (
            torch.arange(num_tokens, device=device, dtype=torch.long)
            .unsqueeze(1)
            .expand(-1, top_k)
            .reshape(-1)
        )

        dest_ranks = torch.div(flat_expert_ids, self.local_num_experts, rounding_mode="floor")
        sort_idx = torch.argsort(dest_ranks, stable=True)
        sorted_tokens = hidden_states.index_select(0, flat_token_ids.index_select(0, sort_idx))
        sorted_expert_ids = flat_expert_ids.index_select(0, sort_idx)
        sorted_dest = dest_ranks.index_select(0, sort_idx)

        send_counts = torch.bincount(sorted_dest, minlength=self.ep_size)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=self.ep_group)

        send_splits = send_counts.tolist()
        recv_splits = recv_counts.tolist()
        total_recv = int(sum(recv_splits))

        recv_expert_ids = torch.empty(total_recv, device=device, dtype=sorted_expert_ids.dtype)
        dist.all_to_all_single(
            recv_expert_ids,
            sorted_expert_ids.contiguous(),
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=self.ep_group,
        )

        recv_tokens = torch.distributed.nn.functional.all_to_all_single(
            torch.empty((total_recv, hidden_dim), device=device, dtype=dtype),
            sorted_tokens.contiguous(),
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=self.ep_group,
        )

        gate_up_w = self.gate_up_proj
        down_w = self.down_proj
        if total_recv > 0:
            local_eids = recv_expert_ids - self.expert_start
            local_sort = torch.argsort(local_eids, stable=True)
            e_counts = torch.bincount(local_eids, minlength=self.local_num_experts)
            offs = torch.cumsum(e_counts, dim=0, dtype=torch.int32)
            local_in = recv_tokens.index_select(0, local_sort)

            gu = grouped_linear(local_in, gate_up_w, offs)
            gate, up = gu.chunk(2, dim=-1)
            mid = self.act_fn(gate) * up
            local_out_sorted = grouped_linear(mid, down_w, offs)

            local_out = torch.empty_like(local_out_sorted)
            local_out.index_copy_(0, local_sort, local_out_sorted)
        else:
            local_out = (gate_up_w.sum() * 0.0 + down_w.sum() * 0.0).to(dtype) + recv_tokens

        combined_sorted = torch.distributed.nn.functional.all_to_all_single(
            torch.empty_like(sorted_tokens),
            local_out.contiguous(),
            output_split_sizes=send_splits,
            input_split_sizes=recv_splits,
            group=self.ep_group,
        )

        orig_token_ids = flat_token_ids.index_select(0, sort_idx)
        orig_weights = flat_weights.index_select(0, sort_idx).to(dtype).unsqueeze(-1)
        weighted = combined_sorted * orig_weights

        out = torch.zeros((num_tokens, hidden_dim), device=device, dtype=dtype)
        out.index_add_(0, orig_token_ids, weighted)
        return out


def detect_stage1_think_loop(text: str) -> tuple[bool, str]:
    if "</think>" in text:
        return False, ""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 24]
    if len(lines) >= 5:
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= 5:
                return True, "think_repeat_line"
    tail = text[-2400:]
    if len(tail) >= 320:
        seen: dict[str, int] = {}
        for i in range(0, len(tail) - 48, 24):
            seg = tail[i : i + 48].strip()
            if len(seg) >= 32:
                seen[seg] = seen.get(seg, 0) + 1
                if seen[seg] >= 5:
                    return True, "think_repeat_ngram"
    return False, ""


def parse_canvas(val: Any) -> list[int]:
    if isinstance(val, list) and len(val) == 2:
        return [int(val[0]), int(val[1])]
    if isinstance(val, str):
        try:
            p = json.loads(val)
            if isinstance(p, list) and len(p) == 2:
                return [int(p[0]), int(p[1])]
        except Exception:
            pass
    return [1000, 1000]


def resolve_image_path(row: dict[str, Any]) -> str:
    from meanflow_runtime import episode, score_path

    # Only configured image roots are allowed. Ignore untrusted embedded resource paths.
    ep = episode(row)
    train = score_path("pairs_root") / ep / "image.png"
    fixed = score_path("fixed_images") / (ep + ".png")
    file = train if "gold_sha" in row else fixed
    if file.resolve() != file or not file.is_file():
        raise ValueError("Missing or redirected input")
    return str(file)


def compute_conditional_gdpo_advantages(
    rollouts: list[dict[str, Any]],
    group_size: int,
    weights: tuple[float, float, float, float, float] = (2.0, 1.4, 1.0, 0.8, 0.6),
) -> tuple[list[float], dict[str, float]]:
    """v7.1 Conditional GDPO: 5-dim decoupled group normalization gated on compile."""
    n = len(rollouts)
    raw_adv = [0.0] * n
    w_comp, w_rec, w_box, w_sty, w_lbl = weights
    eps = 1e-6

    def _norm(vals: list[float]) -> list[float]:
        if len(vals) <= 1:
            return [0.0] * len(vals)
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var)
        if std < 1e-5:
            return [0.0] * len(vals)
        return [(v - mean) / (std + eps) for v in vals]

    by_group: dict[int, list[int]] = {}
    for i, r in enumerate(rollouts):
        by_group.setdefault(r["group_idx"], []).append(i)

    for _g, idxs in by_group.items():
        comp_vals = [rollouts[i]["r_compile"] for i in idxs]
        comp_norm = _norm(comp_vals)

        compiled_pos = [k for k, i in enumerate(idxs) if rollouts[i]["r_compile"] > 0.5]
        rec_norm = [0.0] * len(idxs)
        box_norm = [0.0] * len(idxs)
        sty_norm = [0.0] * len(idxs)
        lbl_norm = [0.0] * len(idxs)
        if len(compiled_pos) >= 2:
            rn = _norm([rollouts[idxs[k]]["r_recall"] for k in compiled_pos])
            bn = _norm([rollouts[idxs[k]]["r_box"] for k in compiled_pos])
            sn = _norm([rollouts[idxs[k]]["r_style"] for k in compiled_pos])
            ln = _norm([rollouts[idxs[k]]["r_label"] for k in compiled_pos])
            for pos, k in enumerate(compiled_pos):
                rec_norm[k] = rn[pos]
                box_norm[k] = bn[pos]
                sty_norm[k] = sn[pos]
                lbl_norm[k] = ln[pos]

        for k, i in enumerate(idxs):
            raw_adv[i] = (
                w_comp * comp_norm[k]
                + w_rec * rec_norm[k]
                + w_box * box_norm[k]
                + w_sty * sty_norm[k]
                + w_lbl * lbl_norm[k]
            )

    # Batch-level re-standardization (GDPO)
    mean_a = sum(raw_adv) / max(1, n)
    std_a = math.sqrt(sum((a - mean_a) ** 2 for a in raw_adv) / max(1, n))
    if std_a > 1e-5:
        advs = [max(-5.0, min(5.0, (a - mean_a) / (std_a + eps))) for a in raw_adv]
    else:
        advs = [0.0] * n

    stats = {
        "global_reward": sum(r["global_reward"] for r in rollouts) / max(1, n),
        "r_compile": sum(r["r_compile"] for r in rollouts) / max(1, n),
        "r_recall": sum(r["r_recall"] for r in rollouts) / max(1, n),
        "r_box": sum(r["r_box"] for r in rollouts) / max(1, n),
        "r_style": sum(r["r_style"] for r in rollouts) / max(1, n),
        "r_label": sum(r["r_label"] for r in rollouts) / max(1, n),
        "stop_eos_rate": sum(1 for r in rollouts if r["stop_reason"] == "eos") / max(1, n),
        "loop_abort_rate": sum(1 for r in rollouts if r["stop_reason"] == "abort") / max(1, n),
        "mean_comp_tokens": sum(r["completion_tokens"] for r in rollouts) / max(1, n),
        "adv_std": std_a,
        "raw_adv": raw_adv,
        "adv_mean": mean_a,
    }
    return advs, stats


# ---------------------------------------------------------------------------
# Model setup, grad clip, checkpoint & fast NVMe weight sync
# ---------------------------------------------------------------------------
def setup_ep_fsdp2_model(
    model_path: str,
    dp_mesh: Any,
    full_mesh: Any,
    ep_group: dist.ProcessGroup,
    ep_rank: int,
    ep_size: int,
    device: torch.device,
) -> tuple[nn.Module, nn.Module, list[nn.Module], set[int]]:
    vlm = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
    )
    vlm.config.use_cache = False
    if hasattr(vlm.config, "text_config"):
        vlm.config.text_config.use_cache = False
        vlm.config.text_config.output_router_logits = False

    ple_modules: list[nn.Module] = []
    for _name, mod in vlm.named_modules():
        if hasattr(mod, "ngram_embedding") and isinstance(mod.ngram_embedding, nn.Embedding):
            mod.ngram_embedding.weight.requires_grad_(False)
            mod.ngram_embedding.to("cpu")
            ple_modules.append(mod.ngram_embedding)
            for _bname, buf in mod.named_buffers(recurse=False):
                buf.data = buf.data.to(device)

    ep_expert_modules: list[MeanFlowEPExperts] = []
    for mod in vlm.modules():
        if (
            hasattr(mod, "experts")
            and hasattr(mod.experts, "gate_up_proj")
            and hasattr(mod.experts, "down_proj")
        ):
            ep_mod = MeanFlowEPExperts(mod.experts, ep_group=ep_group, ep_rank=ep_rank, ep_size=ep_size)
            mod.experts = ep_mod
            ep_expert_modules.append(ep_mod)

    gc.collect()
    vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fsdp_modules: list[nn.Module] = []

    for ep_mod in ep_expert_modules:
        fully_shard(ep_mod, mesh=dp_mesh, mp_policy=mp_policy)
        fsdp_modules.append(ep_mod)

    ple_param_set = {p for pm in ple_modules for p in pm.parameters()}
    text_model = vlm.model.language_model if hasattr(vlm.model, "language_model") else vlm.model
    for layer in text_model.layers:
        layer_ignored = {p for p in layer.parameters() if p in ple_param_set}
        kwargs: dict[str, Any] = {"mesh": full_mesh, "mp_policy": mp_policy}
        if layer_ignored:
            kwargs["ignored_params"] = layer_ignored
        fully_shard(layer, **kwargs)
        fsdp_modules.append(layer)

    if hasattr(vlm.model, "visual"):
        vis = vlm.model.visual
        if hasattr(vis, "blocks"):
            for blk in vis.blocks:
                fully_shard(blk, mesh=full_mesh, mp_policy=mp_policy)
                fsdp_modules.append(blk)
        fully_shard(vis, mesh=full_mesh, mp_policy=mp_policy)
        fsdp_modules.append(vis)

    if hasattr(text_model, "embed_tokens"):
        fully_shard(text_model.embed_tokens, mesh=full_mesh, mp_policy=mp_policy)
        fsdp_modules.append(text_model.embed_tokens)
    if hasattr(text_model, "hyper_connection_mixer"):
        mixer = text_model.hyper_connection_mixer
        fully_shard(mixer, mesh=full_mesh, mp_policy=mp_policy)
        fsdp_modules.append(mixer)
    if hasattr(text_model, "norm"):
        fully_shard(text_model.norm, mesh=full_mesh, mp_policy=mp_policy)
        fsdp_modules.append(text_model.norm)

    from meanflow_objective_v59 import VersionedHead

    loss_head = VersionedHead(vlm.lm_head, chunk_size=1024)
    # FSDP would also convert the fp32 response mask and advantages to bf16.
    head_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    fully_shard(loss_head, mesh=full_mesh, mp_policy=head_policy)
    fsdp_modules.append(loss_head)

    for p in vlm.parameters():
        if p in ple_param_set:
            continue
        if not isinstance(p, DTensor) and p.device.type != "cuda":
            p.data = p.data.to(device)
    for b in vlm.buffers():
        if b.device.type != "cuda":
            b.data = b.data.to(device)

    expert_param_ids = {id(p) for ep_mod in ep_expert_modules for p in ep_mod.parameters()}
    return vlm, loss_head, fsdp_modules, expert_param_ids


def scale_and_clip_grads(
    params: list[nn.Parameter],
    expert_param_ids: set[int],
    dp_size: int,
    world_size: int,
    max_norm: float,
    device: torch.device,
    normalization: float = 1.0,
) -> float:
    dense_sq = torch.zeros((), device=device, dtype=torch.float32)
    expert_sq = torch.zeros((), device=device, dtype=torch.float32)
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
        if normalization != 1.0:
            g.mul_(normalization)
        if id(p) in expert_param_ids:
            g.div_(float(world_size // dp_size))
            expert_sq += g.float().pow(2).sum()
        else:
            dense_sq += g.float().pow(2).sum()
    dist.all_reduce(dense_sq, op=dist.ReduceOp.SUM)
    dist.all_reduce(expert_sq, op=dist.ReduceOp.SUM)
    total_norm = torch.sqrt(dense_sq + expert_sq).item()
    if max_norm > 0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for p in params:
            if p.grad is not None:
                g = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
                g.mul_(scale)
    return float(total_norm)
