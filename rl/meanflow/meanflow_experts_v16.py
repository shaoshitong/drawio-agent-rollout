"""EP4 with the original router and permutation, reducing each token's top-k slots once."""

from __future__ import annotations
import hashlib
from pathlib import Path
import torch
import torch.distributed as dist
import meanflow_core_v10 as core
from meanflow_core_v10 import grouped_linear


class SelectExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, tokens, permutation, k):
        ctx.save_for_backward(permutation)
        ctx.k = k
        return hidden.index_select(0, tokens.index_select(0, permutation))

    @staticmethod
    def backward(ctx, g):
        (permutation,) = ctx.saved_tensors
        # The adjoint of duplicating the token into the original k slots is
        # their sum, in the same slot order used for the forward combination.
        buf = torch.empty_like(g)
        buf.index_copy_(0, permutation, g)
        return buf.view(-1, ctx.k, g.shape[-1]).sum(dim=1), None, None, None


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
        torch.arange(num_tokens, device=device, dtype=torch.long).unsqueeze(1).expand(-1, top_k).reshape(-1)
    )

    dest_ranks = torch.div(flat_expert_ids, self.local_num_experts, rounding_mode="floor")
    sort_idx = torch.argsort(dest_ranks, stable=True)
    sorted_tokens = SelectExperts.apply(hidden_states, flat_token_ids, sort_idx, top_k)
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

    orig_weights = flat_weights.index_select(0, sort_idx).to(dtype).unsqueeze(-1)
    weighted = combined_sorted * orig_weights

    # 'sort_idx' is the existing permutation to EP destinations. Every pair
    # (token, top-k slot) occurs once. Undo that permutation before summation.
    slots = torch.empty_like(weighted)
    slots.index_copy_(0, sort_idx, weighted)
    return slots.view(num_tokens, top_k, hidden_dim).sum(dim=1)


def install():
    from meanflow_runtime import source_record

    assert (
        hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()
        == source_record()["modules"]["meanflow_core_v10.py"]
    )
    assert core.MeanFlowEPExperts.forward.__module__ == "meanflow_core_v10"
    core.MeanFlowEPExperts.forward = forward
