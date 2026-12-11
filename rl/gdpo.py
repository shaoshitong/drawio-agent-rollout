"""Conditional GDPO + Dynamic Failure Floor + 80/20 IR-Think Segment Weighting (v7.1)."""

from __future__ import annotations

import math
from typing import Any
import torch

try:
    from areal.infra.rpc.rtensor import RTensor
except Exception:
    RTensor = None  # type: ignore[assignment]

# (r_compile, r_recall, r_box*cov, r_style*cov, r_label*cov)
GDPO_WEIGHTS = (2.0, 1.4, 1.0, 0.8, 0.6)
GDPO_SIGMA_MIN = (0.10, 0.05, 0.05, 0.05, 0.05)
FAIL_FLOOR_MARGIN = 0.5
A_HAT_CLAMP = 6.0


def compute_conditional_gdpo_scores(
    vecs: torch.Tensor,
    group_size: int,
    weights: tuple[float, ...] = GDPO_WEIGHTS,
    sigma_min: tuple[float, ...] = GDPO_SIGMA_MIN,
) -> torch.Tensor:
    N, D = vecs.shape
    assert D == len(weights) == len(sigma_min)
    device = vecs.device
    v = vecs.float()
    adv_dim = torch.zeros_like(v)
    w_t = torch.tensor(weights, dtype=torch.float32, device=device)

    for start in range(0, N, group_size):
        end = min(N, start + group_size)
        gv = v[start:end]
        if end - start <= 1:
            continue

        # Dim 0: compile over full group
        c_vals = gv[:, 0]
        c_std = c_vals.std(unbiased=False)
        if c_std > 1e-6:
            adv_dim[start:end, 0] = (c_vals - c_vals.mean()) / torch.clamp(c_std, min=sigma_min[0])

        # Dims 1..4: quality dims over compiled subset C only; dynamic floor strictly below min(a_c)
        c_mask = c_vals > 0.5
        f_mask = ~c_mask
        n_comp = int(c_mask.sum().item())

        for d in range(1, D):
            if n_comp >= 2:
                vals_c = gv[c_mask, d]
                mu_c = vals_c.mean()
                sd_c = torch.clamp(vals_c.std(unbiased=False), min=sigma_min[d])
                a_c = (vals_c - mu_c) / sd_c
                adv_dim[start:end, d][c_mask] = a_c
                if f_mask.any():
                    adv_dim[start:end, d][f_mask] = a_c.min() - FAIL_FLOOR_MARGIN
            else:
                adv_dim[start:end, d] = 0.0

    a_hat = (adv_dim * w_t.unsqueeze(0)).sum(dim=-1).clamp(-A_HAT_CLAMP, A_HAT_CLAMP)
    if N >= 2:
        b_std = a_hat.std(unbiased=False)
        if b_std > 1e-6:
            a_gdpo = (a_hat - a_hat.mean()) / (b_std + 1e-6)
        else:
            a_gdpo = a_hat - a_hat.mean()
    else:
        a_gdpo = a_hat
    return a_gdpo


def apply_gdpo_to_rollout_batch(rollout_batch: list[dict[str, Any]], group_size: int) -> None:
    """In-place replace traj[rewards] with Conditional GDPO advantages and apply 80/20 IR-think weighting."""
    if not rollout_batch:
        return
    has_gdpo = all(isinstance(t, dict) and "gdpo_vec" in t for t in rollout_batch)
    if not has_gdpo:
        keys_sample = list(rollout_batch[0].keys()) if isinstance(rollout_batch[0], dict) else type(rollout_batch[0]).__name__
        raise RuntimeError(f"[V7.1-GDPO] gdpo_vec missing from rollout_batch! sample keys={keys_sample}")

    raw_vecs = [t.pop("gdpo_vec") for t in rollout_batch]
    if RTensor is not None:
        raw_vecs = RTensor.localize(raw_vecs)
    vecs = torch.cat([torch.as_tensor(v, dtype=torch.float32).reshape(-1, 5).cpu() for v in raw_vecs], dim=0)
    gdpo_adv = compute_conditional_gdpo_scores(vecs, group_size=group_size)

    has_seg = all(isinstance(t, dict) and "seg_adv_scale" in t for t in rollout_batch)
    raw_seg = [t.pop("seg_adv_scale") for t in rollout_batch] if has_seg else None
    raw_tok = [t["token_rewards"] for t in rollout_batch] if (has_seg and all("token_rewards" in t for t in rollout_batch)) else None
    if has_seg and raw_seg is not None and RTensor is not None:
        raw_seg = RTensor.localize(raw_seg)
    if raw_tok is not None and RTensor is not None:
        raw_tok = RTensor.localize(raw_tok)

    offset = 0
    seg_applied = 0
    for idx, t in enumerate(rollout_batch):
        orig_r = t["rewards"]
        orig_shape = tuple(orig_r.shape)
        n_i = int(math.prod(orig_shape)) if orig_shape else 1
        new_r = gdpo_adv[offset : offset + n_i].to(dtype=torch.float32).reshape(orig_shape)
        t["rewards"] = new_r

        if has_seg and raw_seg is not None and raw_tok is not None:
            seg_s = torch.as_tensor(raw_seg[idx], dtype=torch.float32).cpu()
            tok_r = torch.as_tensor(raw_tok[idx], dtype=torch.float32).cpu()
            # Broadcast trajectory scalar new_r over sequence dim:
            # A_final = new_r + ((seg_s - 1.0) * new_r + seg_s * tok_r) = seg_s * (new_r + tok_r)
            a_bcast = new_r.reshape(-1, *([1] * (tok_r.ndim - 1)))
            t["token_rewards"] = (seg_s - 1.0) * a_bcast + seg_s * tok_r
            seg_applied += 1

        offset += n_i

    print(
        f"[V7.1-GDPO] applied N={vecs.shape[0]} G={group_size} w={GDPO_WEIGHTS} seg80_20={seg_applied}/{len(rollout_batch)} "
        f"adv_mean={gdpo_adv.mean().item():+.4f} adv_std={gdpo_adv.std(unbiased=False).item():.4f} "
        f"comp={vecs[:,0].mean().item():.3f} rec={vecs[:,1].mean().item():.3f} "
        f"r_box={vecs[:,2].mean().item():.3f} r_sty={vecs[:,3].mean().item():.3f} r_lbl={vecs[:,4].mean().item():.3f}",
        flush=True,
    )
