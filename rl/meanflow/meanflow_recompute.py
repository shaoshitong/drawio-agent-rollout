"""Bound the memory of prefill recomputation without slicing sequence operations."""

from functools import wraps
import torch
from torch.utils.checkpoint import checkpoint
from meanflow_query_v11 import model_class


def isolate(cls):
    raw = cls.forward

    @wraps(raw)
    def forward(self, x, *args, **kw):
        if x.ndim != 3 or x.shape[1] <= 24576 or not torch.is_grad_enabled():
            return raw(self, x, *args, **kw)
        # The outer checkpoint recomputes the whole decoder layer in backward.
        # Nest a checkpoint inside each expensive region so their saved FP32
        # intermediates are not simultaneously resident. Preserve the native op.
        return checkpoint(raw, self, x, *args, use_reentrant=False, preserve_rng_state=True, **kw)

    cls.forward = forward


def install():
    isolate(model_class("gated_residual"))
    isolate(model_class("embedding_layer"))
    isolate(model_class("norm"))
