"""Continuous compiler reward V1. No renderer or training framework required."""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from math import isfinite, nextafter

from drawio.compiler import ir
from drawio.compiler.meanflow_style import effective_style, positive

VERSION = "V1"
CATEGORIES = ("font", "border", "line", "arrow")


def size_score(target, prediction):
    """Symmetric relative to gold. Invalid or absent values never earn credit."""
    t, p = positive(target), positive(prediction)
    if t is None or p is None:
        return 0.0
    if t == p:
        return 1.0
    error = 2.0 * (abs(p - t) / t)
    return min(nextafter(1.0, 0.0), 1.0 / (1.0 + error * error))


def _font_pairs(gold, pred):
    # A uniform font is a cell property, independent of label accuracy.
    # Multiple sizes need a text correspondence. Weight visible gold characters,
    # never prediction spans. Missing characters retain their zero in the mean.
    if not pred.fonts:
        return [(g, None) for g in gold.fonts]
    if all(f.value == gold.fonts[0].value for f in gold.fonts) and all(
        f.value == pred.fonts[0].value for f in pred.fonts
    ):
        # An explicit span with the same effective size is still a uniform label.
        return [(gold.fonts[0], pred.fonts[0])]
    if gold.text == pred.text:
        return list(zip(gold.fonts, pred.fonts, strict=True))
    aligned = [None] * len(gold.text)
    matcher = SequenceMatcher(None, gold.text, pred.text, autojunk=max(len(gold.text), len(pred.text)) > 2048)
    for i, j, n in matcher.get_matching_blocks():
        aligned[i : i + n] = pred.fonts[j : j + n]
    return list(zip(gold.fonts, aligned, strict=True))


class SizeStats:
    """Aggregate CPU scalars for matched objects. One observation per property."""

    def __init__(self, gold_scale, pred_scale):
        self.gold_scale = gold_scale
        self.pred_scale = pred_scale
        self.groups = {key: Counter() for key in CATEGORIES}

    def measure(self, key, pairs):
        counters = self.groups[key]
        counters["count"] += 1
        counters["gold_default"] += any(g.defaulted for g, _ in pairs)
        counters["pred_default"] += any(p and p.defaulted for _, p in pairs)
        total = error = 0.0
        valid = 0
        issues = set()
        for g, p in pairs:
            t = positive(g.value * self.gold_scale) if g.value else None
            if t is None:
                issues.add("gold_unresolved")
                issues.add("gold_" + g.unresolved)
            elif p is None:
                issues.add("pred_missing")
            elif not p.value or not positive(p.value * self.pred_scale):
                issues.add("pred_invalid")
            else:
                value = p.value * self.pred_scale
                total += size_score(t, value)
                relative = abs(value - t) / t
                if isfinite(relative):
                    error += relative / len(pairs)
                    valid += 1
                else:
                    issues.add("error_overflow")
        counters.update(issues)
        score = total / len(pairs)
        counters["score"] += score
        if valid:
            avg = error * (len(pairs) / valid)
            if isfinite(counters["relative_error"] + avg):
                counters["relative_error"] += avg
                counters["error_count"] += 1
            else:
                counters["error_overflow"] += 1
        return score

    def summary(self):
        out = {"gold_style_scale": self.gold_scale, "pred_style_scale": self.pred_scale}
        for kind, group in self.groups.items():
            prefix = f"size_{kind}_"
            for field in (
                "count",
                "gold_default",
                "pred_default",
                "gold_unresolved",
                "gold_html",
                "gold_invalid_number",
                "pred_invalid",
                "pred_missing",
                "error_count",
                "error_overflow",
            ):
                out[prefix + field] = group[field]
            out[prefix + "score"] = group["score"] / max(1, group["count"])
            out[prefix + "relative_error"] = group["relative_error"] / max(1, group["error_count"])
        return out


def style_score(gold_graph, pred_graph, x, y, stats, color_score):
    gs, gv, gc = gold_graph.visible_style(x)
    ps, pv, pc = pred_graph.visible_style(y)
    vertex = x.kind == ir.VERTEX
    gold = effective_style(x, gold_graph.cells)
    pred = effective_style(y, pred_graph.cells)
    sizes = []
    if gold.fonts:
        sizes.append(stats.measure("font", _font_pairs(gold, pred)))
    if gold.stroke:
        sizes.append(stats.measure("border" if vertex else "line", [(gold.stroke, pred.stroke)]))
    for side, (_, target) in gold.markers.items():
        other = pred.markers.get(side)
        sizes.append(stats.measure("arrow", [(target, other[1] if other else None)]))

    if gv != pv or gc != pc:
        return 0.0
    # Keep the existing non-size comparisons, fixing their denominator on
    # the gold side. Resolve arrow type independently from head length.
    colors = ("fillColor", "strokeColor", "fontColor") if vertex else ("strokeColor",)
    flags = ("rounded", "dashed", "fontStyle") if vertex else ("dashed",)
    parts = []
    for key in colors:
        if key == "strokeColor" and gold.stroke is None:
            # A named text/group style or strokeColor=none has no visible border.
            parts.append(float(pred.stroke is None))
        elif key in gs:
            parts.append(color_score(gs[key], ps.get(key, "")))
    if vertex and ("shape" in gs or gold.shape not in ("label", None)):
        parts.append(float(gold.shape == pred.shape))
    parts.extend(float(gs[k] == ps.get(k)) for k in flags if k in gs)
    if not vertex:
        # A one-headed connector has one type/direction term. An extra
        # head changes direction, while an absent opposite end earns no bonus.
        if len(gold.markers) == 1:
            side, (kind, _) = next(iter(gold.markers.items()))
            parts.append(float(gold.markers.keys() == pred.markers.keys() and pred.markers[side][0] == kind))
        else:
            for side in ("start", "end"):
                if side in gold.markers or side + "Arrow" in gs:
                    a, b = gold.markers.get(side), pred.markers.get(side)
                    parts.append(float((a and a[0]) == (b and b[0])))
    means = [sum(values) / len(values) for values in (parts, sizes) if values]
    return sum(means) / len(means) if means else 1.0
