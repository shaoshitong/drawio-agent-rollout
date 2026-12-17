"""Query tiling for single, unpadded long examples. Native projections, selectors and SDPA."""

import math, hashlib
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.checkpoint import checkpoint
from importlib import import_module
from meanflow_runtime import train, pin

from importlib.util import find_spec
from functools import lru_cache

THRESHOLD = 16384
TILE = 4096
native = index_forward = attn_forward = None
apply_rotary_pos_emb = prepare_compression_groups = None


@lru_cache(maxsize=1)
def verify_backend():
    settings = train()["model"]
    spec = find_spec(settings["module"])
    if (
        spec is None
        or not spec.origin
        or hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest() != pin("backend")
    ):
        raise ValueError("Unexpected installed model backend")
    backend = import_module(settings["module"])
    if Path(backend.__file__).resolve() != Path(spec.origin).resolve() or hashlib.sha256(
        Path(backend.__file__).read_bytes()
    ).hexdigest() != pin("backend"):
        raise ValueError("Model backend changed during import")
    for name in ("apply_rotary_pos_emb", "prepare_compression_groups", "select_compression_indices"):
        assert callable(getattr(backend, name))
    for name in ("indexer", "attention", "gated_residual", "embedding_layer", "norm"):
        assert callable(getattr(backend, settings[name]).forward)
    return backend


def model_class(role):
    return getattr(verify_backend(), train()["model"][role])


@torch.no_grad()
def long_index(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    if hidden_states.shape[1] <= THRESHOLD:
        return index_forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
    assert cache is None and hidden_states.shape[0] == 1
    assert attention_mask.shape == (1, 1 + hidden_states.shape[1])
    assert kwargs.get("cu_seq_lens_q") is None
    batch_size, seq_length, _ = hidden_states.shape
    hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
    group_size = self.compress_ratio
    tail = cache.get_compression_tail(self.layer_idx) if cache is not None else None

    cos, sin = position_embeddings
    qk = self.index_qk_proj(hidden_states)
    q, k = torch.split(
        qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
    )

    q = self.q_layernorm(q.reshape(*hidden_shape))
    q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
    k = k.reshape(*hidden_shape).squeeze(2)

    # Retain group-start M-RoPE across decoding steps.
    rope_dim = cos.shape[-1]
    states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)

    # Get pools and tails (of keys, cos, and sin) of size compress_ratio
    groups, tail = prepare_compression_groups(
        states, attention_mask, group_size=group_size, tail=tail, **kwargs
    )

    # Compress pools by mean -> norm -> (grouped) rope
    keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)

    k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
    k = apply_rotary_pos_emb(
        k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
    ).squeeze(2)

    if cache is not None:
        k = cache.update_compressed_states(
            k, self.layer_idx, attention_mask, seq_length, group_size=group_size, tail=tail, groups=groups
        )

    # Each tile retains every compressed key and its global coordinate. The
    # cumulative count prefix ends exactly on the final query of the tile.
    result = []
    for left in range(0, seq_length, TILE):
        right = min(seq_length, left + TILE)
        scores = torch.matmul(q[:, left:right].float(), k.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
        ix = native.select_compression_indices(
            scores, attention_mask[:, : right + 1], self.token_budget, group_size=group_size, **kwargs
        )
        result.append(ix)
        del scores
    return torch.cat(result, dim=1)


def long_attention(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
    if hidden_states.shape[1] <= THRESHOLD:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return attn_forward(
                self, hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs
            )
    assert cache is None and hidden_states.shape[0] == 1 and self.attention_dropout == 0.0
    assert self.config._attn_implementation == "sdpa"
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    topk_indices = self.indexer(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        cache=cache,
        **kwargs,
    )

    iface = native.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, native.eager_attention_forward
    )

    def block(q, k, v, indices):
        mask = native.build_attention_mask_from_topk(
            self.config, topk_indices=indices, query_states=q, kv_length=k.shape[-2]
        )
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out, _ = iface(self, q, k, v, mask, dropout=0.0, scaling=self.scaling, indices=indices, **kwargs)
        return out

    result = []
    for left in range(0, input_shape[1], TILE):
        right = min(input_shape[1], left + TILE)
        result.append(
            checkpoint(
                block,
                query_states[:, :, left:right],
                key_states,
                value_states,
                topk_indices[:, left:right],
                use_reentrant=False,
                preserve_rng_state=False,
            )
        )
    attn_output = torch.cat(result, dim=1).reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output * torch.sigmoid(gate)), None


def install():
    global native, index_forward, attn_forward, apply_rotary_pos_emb, prepare_compression_groups
    assert native is None
    native = verify_backend()
    assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest() == pin("backend")
    apply_rotary_pos_emb = native.apply_rotary_pos_emb
    prepare_compression_groups = native.prepare_compression_groups
    index_forward = model_class("indexer").forward
    attn_forward = model_class("attention").forward
    assert index_forward is not long_index and attn_forward is not long_attention
    model_class("indexer").forward = long_index
    model_class("attention").forward = long_attention
