"""Actor loss with sampled action IDs and versioned token-level importance weights."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np
from PIL import Image


def prepare(rec, adv, proc, eid, limit):
    # Only process the input. The generated response must never be re-tokenized.
    with Image.open(rec["image_path"]) as image:
        p = proc(input_ids=[rec["prompt_ids"]], images=[image.convert("RGB")], return_tensors="pt")
    q = p["input_ids"].shape[-1]
    assert q == rec["prompt_tokens"], ("mm prompt count", q, rec["prompt_tokens"])
    ids = torch.from_numpy(rec["ids"]).long()
    length = ids.numel()
    start, n = rec["first_n"], rec["forced_n"]
    assert q > 0 and length + q <= limit and rec["completion_tokens"] == length - n > 0
    if n:
        assert 0 < start < start + n < length and rec["think_repeat_closed"]
    mask = torch.ones(length, dtype=torch.float32)
    mask[start : start + n] = 0.0
    close = (ids == eid).nonzero(as_tuple=True)[0]
    end = int(close[0]) + 1 if close.numel() else length
    if n:
        assert start < end <= start + n
    weight = mask * float(adv)
    weight[:end] *= 0.2
    lens = rec["lengths"]
    pos = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(lens, dtype=np.int64)])
    assert len(lens) == length and pos[-1] == len(rec["choices"])
    # Indices refer to response rows. All index construction stays on the host.
    rows = torch.from_numpy(np.repeat(np.arange(length, dtype=np.int64), lens))
    spans = tuple(
        (s, min(length, s + 1024), int(pos[s]), int(pos[min(length, s + 1024)]))
        for s in range(0, length, 1024)
    )
    out = {
        "input_ids": torch.cat((p["input_ids"], ids[None]), dim=1),
        "attention_mask": torch.cat((p["attention_mask"], p["attention_mask"].new_ones((1, length))), dim=1),
        "loss_mask": mask,
        "token_adv": weight,
        "mu": torch.from_numpy(rec["mu"]),
        "support": torch.from_numpy(rec["choices"]).long(),
        "rows": rows,
        "spans": spans,
    }
    if p.get("mm_token_type_ids") is not None:
        x = p["mm_token_type_ids"]
        out["mm_token_type_ids"] = torch.cat((x, x.new_zeros((1, length))), dim=1)
    for k in ["pixel_values", "image_grid_thw"]:
        if k in p:
            out[k] = p[k]
    return out


def corrected(logits, target, adv, mask, mu, rows, choices):
    # Compare against the recorded behavior policy on its exact top-p support.
    # The ratio reweights the original score-function gradient, including
    # singleton actions. No gradients flow through the importance weights.
    picked = logits.gather(1, target[:, None]).flatten()
    with torch.no_grad():
        values = logits[rows, choices] / 1.0
        top = torch.full_like(picked, -torch.inf)
        top.scatter_reduce_(0, rows, values, reduce="amax")
        mass = torch.zeros_like(top)
        mass.scatter_add_(0, rows, (values - top[rows]).exp())
        current = picked / 1.0 - top - mass.log()
        delta = current - mu
        ratio = delta.clamp(-40.0, 40.0).exp()
        bounded = ratio.clamp(0.8, 1.2)
        coef = bounded * adv * mask
        stats = torch.stack(
            [
                mask.sum(),
                (mask * delta).sum(),
                (mask * delta.abs()).sum(),
                (mask * ((ratio < 0.8) | (ratio > 1.2))).sum(),
                (mask * ratio).sum(),
                (mask * ratio.square()).sum(),
                (mask * bounded).sum(),
                (mask * bounded.square()).sum(),
            ]
        )
    return coef, stats


class VersionedHead(nn.Module):
    def __init__(self, lm_head, chunk_size=1024):
        super().__init__()
        self.lm_head = lm_head
        assert chunk_size == 1024

    def forward(self, hidden, input_ids, adv, mask, mu, rows, support, spans):
        assert adv.dtype == mu.dtype == mask.dtype == torch.float32
        n = adv.shape[0]
        # First action is predicted by the last prompt hidden state.
        h = hidden[0, -n - 1 : -1]
        actions = input_ids[0, -n:]
        assert h.shape[0] == n

        def block(x, target, adv, mask, mu, rows, choices):
            logits = self.lm_head(x).float()
            coef, stats = corrected(logits, target, adv, mask, mu, rows, choices)
            lp = F.log_softmax(logits, dim=-1)
            score = lp.gather(1, target[:, None]).flatten()
            with torch.no_grad():
                entropy = (-(lp.exp() * lp).sum(dim=-1) * mask).sum()
            return -(score * coef).sum(), entropy, stats

        losses = []
        entropies = []
        stats = []
        for a, b, i, j in spans:
            loss, ent, info = checkpoint(
                block,
                h[a:b],
                actions[a:b],
                adv[a:b],
                mask[a:b],
                mu[a:b],
                rows[i:j] - a,
                support[i:j],
                use_reentrant=False,
                preserve_rng_state=False,
            )
            losses.append(loss)
            entropies.append(ent)
            stats.append(info)
        total = torch.stack(stats).sum(0)
        tokens = total[0]
        return torch.stack(losses).sum() / tokens, torch.stack(entropies).sum() / tokens, tokens, total
