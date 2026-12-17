"""Use the project compiler's native assignment for V3.1 feedback."""

from functools import partial
from rl import graph_critic as _base
from rl.graph_critic import (
    CanonicalGraph,
    FAIL_REWARD,
    THINK_BONUS,
    _assignment,
    _hungarian_max,
    compile_bytes,
    compile_gold_bytes,
    compile_ir_jsonl,
    is_high_quality_thinking,
    reward,
)

evaluate_canonical_graphs = partial(_base.evaluate_canonical_graphs, include_gold_index=True)
__all__ = [
    "CanonicalGraph",
    "FAIL_REWARD",
    "THINK_BONUS",
    "_assignment",
    "_hungarian_max",
    "compile_bytes",
    "compile_gold_bytes",
    "compile_ir_jsonl",
    "evaluate_canonical_graphs",
    "is_high_quality_thinking",
    "reward",
]
