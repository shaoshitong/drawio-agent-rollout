"""MeanFlow DMD v6 critic scorer with explicit loop-abort penalty support."""

from __future__ import annotations

import os
import sys
import threading
from typing import Any

from pathlib import Path

_RL_CODE_DIR = os.environ.get("RL_CODE_DIR", str(Path(__file__).resolve().parent))
if _RL_CODE_DIR not in sys.path:
    sys.path.insert(0, _RL_CODE_DIR)

from graph_critic import (  # noqa: E402
    CanonicalGraph,
    compile_gold_drawio,
    compile_ir_jsonl,
    score_rollout,
)

_CACHE_LOCK = threading.Lock()
_GRAPH_CACHE: dict[str, tuple[CanonicalGraph | None, tuple[float, float]]] = {}


def _detect_think_loop(raw_output: str) -> bool:
    """Return True if the <think> prefix contains a severe line repetition loop."""
    think_part = raw_output.split("</think>", 1)[0]
    lines = [ln.strip() for ln in think_part.splitlines() if len(ln.strip()) >= 24]
    if len(lines) < 8:
        return False
    counts: dict[str, int] = {}
    for ln in lines:
        counts[ln] = counts.get(ln, 0) + 1
        if counts[ln] >= 5:
            return True
    return False


def _get_target_graph(
    episode_id: str,
    gold_xml_path: str,
    gold_ir_text: str,
    canvas: list[int],
) -> tuple[CanonicalGraph | None, tuple[float, float]]:
    cache_key = gold_xml_path if gold_xml_path else f"ir:{episode_id}"
    with _CACHE_LOCK:
        cached = _GRAPH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if gold_xml_path:
        graph, csize = compile_gold_drawio(gold_xml_path, target_canvas=canvas)
    elif gold_ir_text:
        try:
            compiled = compile_ir_jsonl(gold_ir_text, emit_jsonl=False)
            if all(compiled.report.get("checks", {}).values()) and compiled.document.pages:
                graph = CanonicalGraph(compiled.document.pages[0])
                csize = (float(canvas[0] or 1000.0), float(canvas[1] or 1000.0))
            else:
                graph, csize = None, (1000.0, 1000.0)
        except Exception:
            graph, csize = None, (1000.0, 1000.0)
    else:
        graph, csize = None, (1000.0, 1000.0)

    with _CACHE_LOCK:
        _GRAPH_CACHE[cache_key] = (graph, csize)
    return graph, csize


def meanflow_distill_critic_fn(
    prompt: str,
    completions: str,
    prompt_ids: list[int],
    completion_ids: list[int],
    stop_reason: str,
    tokenizer: Any,
    end_think_id: int,
    episode_id: str,
    gold_xml_path: str = "",
    gold_ir_text: str = "",
    canvas: list[int] | None = None,
    **kwargs: Any,
) -> tuple[float, list[Any], dict[str, float]]:
    """Compute canonical-graph distillation critic score + diagnostic scalars."""
    canvas_wh = canvas if canvas and len(canvas) == 2 else [1000, 1000]
    target_graph, csize = _get_target_graph(episode_id, gold_xml_path, gold_ir_text, canvas_wh)
    if target_graph is None:
        return 0.0, [], {"compiled": 0.0, "think_closed": 0.0, "target_missing": 1.0}

    is_loop_abort = str(stop_reason) == "abort"
    norm_stop = "eos" if stop_reason in ("eos", "stop") else str(stop_reason)
    think_loop = _detect_think_loop(completions) or (is_loop_abort and "</think>" not in completions)

    if is_loop_abort:
        diag: dict[str, float] = {
            "compiled": 0.0,
            "think_closed": float("</think>" in completions),
            "think_loop": float(think_loop),
            "stop_eos": 0.0,
            "r_compile": 0.0,
            "r_recall": 0.0,
            "r_box": 0.0,
            "r_style": 0.0,
            "r_label": 0.0,
            "global_reward": -1.5,
        }
        return -1.5, [], diag

    res = score_rollout(
        gen_ids=list(completion_ids),
        raw_output=completions,
        stop_reason=norm_stop,
        think_repeat_closed=think_loop,
        gold_graph=target_graph,
        canvas_size=csize,
        tokenizer=tokenizer,
        end_think_id=end_think_id,
    )

    diag = {
        "compiled": float(res.compiled),
        "think_closed": float("</think>" in completions),
        "think_loop": float(think_loop),
        "stop_eos": float(norm_stop == "eos"),
    }
    for key in (
        "base_score", "recall_score", "box_score", "style_score", "label_score",
        "matched_objects", "target_objects", "missing_objects", "extra_objects",
        "missing_ratio", "global_reward",
    ):
        val = res.stats.get(key)
        if isinstance(val, (int, float)):
            diag[key] = float(val)
    if res.compiled:
        matched_obj = float(res.stats.get("matched_objects", 0.0))
        target_obj = max(1.0, float(res.stats.get("target_objects", 1.0)))
        coverage = max(0.0, min(1.0, matched_obj / target_obj))
        diag["r_compile"] = 1.0
        diag["r_recall"] = float(res.stats.get("recall_score", 0.0))
        diag["r_box"] = float(res.stats.get("box_score", 0.0)) * coverage
        diag["r_style"] = float(res.stats.get("style_score", 0.0)) * coverage
        diag["r_label"] = float(res.stats.get("label_score", 0.0)) * coverage
    else:
        diag["r_compile"] = 0.0
        diag["r_recall"] = 0.0
        diag["r_box"] = 0.0
        diag["r_style"] = 0.0
        diag["r_label"] = 0.0
    return float(res.global_reward), list(res.seg_spans), diag
