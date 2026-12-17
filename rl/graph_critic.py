"""Compiler-canonicalized IR matching & hybrid rubric reward for Img->IR GRPO.

Audit-hardened implementation:
- Hard gate: loop-cut / unclosed </think> / compile or editability failure /
  empty diagram (0 vertices) -> global_reward = -0.05, all tokens fail (-0.05).
- Compiled rollout:
  - Canonicalize predicted JSONL IR via Draw.io compiler (emit_jsonl=False) and
    match against pre-compiled canonical Gold IR using exact pure-NumPy
    Hungarian assignment (NaN/Inf-guarded) + 6-dimension rubric.
  - Maps compiled cell.name -> original JSONL "id" via compiled.source_map so
    per-IR-line segment rewards attach accurately to the exact JSONL lines.
  - O(T) UTF-8-exact token-to-line span mapping with trailing EOS stripping.
  - CJK-aware thinking quality check gated on base_score > 0 (anti-hacking).
  - Exact Gold page dimensions from page.model_attrs (pageWidth / pageHeight).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from math import dist
import re
import sys
from typing import Any

import numpy as np

import os
from pathlib import Path

DRAWIO_REPO = os.environ.get(
    "DRAWIO_REPO",
    str(Path(__file__).resolve().parent.parent),
)
if DRAWIO_REPO not in sys.path:
    sys.path.insert(0, DRAWIO_REPO)

import html
from drawio.compiler import ir
from drawio.compiler.meanflow_style import canvas_scale
from drawio.compiler.compiler import compile_bytes, compile_ir_jsonl

if __package__:
    from . import meanflow_reward as reward
else:
    import meanflow_reward as reward

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def normalize_label(raw_label: str) -> str:
    if not raw_label:
        return ""
    text = HTML_TAG_RE.sub(" ", raw_label)
    text = html.unescape(text)
    return WS_RE.sub(" ", text).strip()

FAIL_REWARD = -1.0
THINK_BONUS = 0.05

VISIBLE_STYLE = set(
    """shape fillColor strokeColor gradientColor fontColor fontSize fontFamily fontStyle
    strokeWidth dashed dashPattern rounded opacity fillOpacity strokeOpacity textOpacity rotation
    startArrow endArrow startFill endFill startSize endSize shadow image flipH flipV align verticalAlign
    direction glass labelBackgroundColor labelBorderColor""".split()
)
STYLE_DEFAULTS = {
    "rounded": "0",
    "dashed": "0",
    "strokeWidth": "1",
    "opacity": "100",
    "fillOpacity": "100",
    "strokeOpacity": "100",
    "textOpacity": "100",
    "shadow": "0",
    "rotation": "0",
    "flipH": "0",
    "flipV": "0",
    "glass": "0",
    "startFill": "1",
    "endFill": "1",
    "fontStyle": "0",
    "labelBackgroundColor": "none",
    "labelBorderColor": "none",
}
ABSENT = object()
CJK_WORD_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9_]+")


def _hungarian_max(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact maximum-weight bipartite matching via O(n^3) Hungarian algorithm.

    Pure NumPy/Python implementation (zero scipy dependency), guarded against
    NaN/Inf inputs so it can never enter an infinite loop.
    """
    n_rows, n_cols = weights.shape
    if n_rows == 0 or n_cols == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    mat = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    transposed = False
    if n_rows > n_cols:
        mat = mat.T
        n_rows, n_cols = mat.shape
        transposed = True

    max_val = float(np.max(mat))
    cost = max_val - mat  # non-negative, finite, shape (n_rows, n_cols)

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            cur_row = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cur_row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[p[j] - 1] = p[j] - 1
            col_ind[p[j] - 1] = j - 1

    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


def _assignment(scores: np.ndarray, min_score: float) -> list[tuple[int, int]]:
    if not scores.size:
        return []
    clipped = np.maximum(scores - min_score, 0.0)
    left, right = _hungarian_max(clipped)
    return [(int(i), int(j)) for i, j in zip(left, right) if scores[i, j] > min_score]


class CanonicalGraph:
    """Canonicalized representation of a single Draw.io page for rubric matching."""

    def __init__(self, page):
        self.cells = page.cells if page else {}
        self.nodes = [c for c in self.cells.values() if c.kind == ir.VERTEX]
        self.edges = [c for c in self.cells.values() if c.kind == ir.EDGE]
        self.origins = ir.page_origins(page) if page else {}
        self.style = {c.uid: dict(c.style or ()) for c in self.nodes + self.edges}
        self.labels = {
            c.uid: normalize_label(c.label or "")
            for c in self.nodes + self.edges
        }
        self.style_scale = 1.0
        self._align: tuple[float, float, float] = (1.0, 0.0, 0.0)

    def align_to_canvas(self, target_w: float, target_h: float) -> None:
        """Align infinite-canvas Draw.io coordinates to the source image [0, W] x [0, H] frame."""
        if not self.nodes or target_w <= 0 or target_h <= 0:
            return
        self._align = (1.0, 0.0, 0.0)
        self.style_scale = canvas_scale(self, target_w, target_h)
        xs, ys = [], []
        for n in self.nodes:
            x, y, w, h = self.box(n)
            xs.extend((x, x + w))
            ys.extend((y, y + h))
        gx0, gx1 = min(xs), max(xs)
        gy0, gy1 = min(ys), max(ys)
        gw = max(1.0, gx1 - gx0)
        gh = max(1.0, gy1 - gy0)
        if gw <= target_w * 1.02 and gh <= target_h * 1.02:
            scale = 1.0
        else:
            scale = min(target_w / gw, target_h / gh)
        dx = (target_w - gw * scale) * 0.5 - gx0 * scale
        dy = (target_h - gh * scale) * 0.5 - gy0 * scale
        self._align = (scale, dx, dy)

    def key(self, cell) -> str:
        return self.style[cell.uid].get("shape", self.style[cell.uid].get(None, cell.kind))

    def box(self, cell) -> tuple[float, float, float, float]:
        geometry = cell.geometry
        if geometry is None:
            return (0.0, 0.0, 0.0, 0.0)
        origin = self.origins.get(cell.uid) or (geometry.x, geometry.y)
        s, dx, dy = self._align
        return (
            float(origin[0]) * s + dx,
            float(origin[1]) * s + dy,
            float(geometry.width) * s,
            float(geometry.height) * s,
        )

    def explicit(self, edge, point):
        if point is None:
            return None
        origin = self.origins.get(edge.uid) or (0, 0)
        s, dx, dy = self._align
        px = (float(origin[0]) + float(point[0])) * s + dx
        py = (float(origin[1]) + float(point[1])) * s + dy
        return (px, py)

    def endpoint(self, edge, side: str):
        terminal = self.cells.get(getattr(edge, side))
        if terminal is not None and terminal.kind == ir.VERTEX:
            x, y, w, h = self.box(terminal)
            return (x + w / 2.0, y + h / 2.0)
        if edge.geometry is None:
            return None
        return self.explicit(edge, getattr(edge.geometry, f"{side}_point", None))

    def parent(self, cell):
        uid = cell.parent
        while uid is not None:
            parent = self.cells.get(uid)
            if parent is None:
                return None
            if parent.kind in (ir.VERTEX, ir.EDGE):
                return uid
            uid = parent.parent
        return None

    def visible_style(self, cell):
        raw = self.style[cell.uid]
        return (
            {
                k: v.lower() if isinstance(v, str) and v.startswith("#") else v
                for k, v in raw.items()
                if k in VISIBLE_STYLE and v != STYLE_DEFAULTS.get(k)
            },
            cell.visible,
            cell.collapsed,
        )


def _unique_label_pairs(left: list[str], right: list[str]) -> list[tuple[int, int]]:
    count_a, count_b = Counter(left), Counter(right)
    index_b = {x: j for j, x in enumerate(right) if x and count_b[x] == 1}
    return [(i, index_b[x]) for i, x in enumerate(left) if x in index_b and count_a[x] == 1]


def _match_nodes(a: CanonicalGraph, b: CanonicalGraph, near: float):
    if not a.nodes or not b.nodes:
        return []
    labels_a = [a.labels[c.uid] for c in a.nodes]
    labels_b = [b.labels[c.uid] for c in b.nodes]
    anchors = _unique_label_pairs(labels_a, labels_b)
    taken_a, taken_b = map(set, zip(*anchors)) if anchors else (set(), set())
    left = [i for i in range(len(a.nodes)) if i not in taken_a]
    right = [i for i in range(len(b.nodes)) if i not in taken_b]
    if not left or not right:
        return [(a.nodes[i], b.nodes[j]) for i, j in anchors]

    aa, bb = [a.nodes[i] for i in left], [b.nodes[j] for j in right]
    pa = np.array([a.box(c) for c in aa], dtype=np.float64)
    pb = np.array([b.box(c) for c in bb], dtype=np.float64)
    pos_a = pa[:, :2] + pa[:, 2:] * 0.5
    pos_b = pb[:, :2] + pb[:, 2:] * 0.5
    center_gap = np.linalg.norm(pos_a[:, None] - pos_b[None, :], axis=2)
    extents = np.minimum(
        np.linalg.norm(pa[:, 2:], axis=1)[:, None],
        np.linalg.norm(pb[:, 2:], axis=1)[None, :],
    )
    proximity = np.maximum(0.0, 1.0 - center_gap / (near + np.minimum(extents * 0.20, near * 2.0)))
    dim_gap = np.abs(pa[:, None, 2:] - pb[None, :, 2:]).sum(axis=2)
    dim_tot = np.maximum(1.0, np.maximum(pa[:, None, 2:], pb[None, :, 2:]).sum(axis=2))
    size_match = np.maximum(0.0, 1.0 - dim_gap / dim_tot)
    la = np.array([a.labels[c.uid] for c in aa], dtype=object)
    lb = np.array([b.labels[c.uid] for c in bb], dtype=object)
    label_match = (la[:, None] == lb[None, :]) & (la[:, None] != "")
    shape_match = (
        np.array([a.key(c) for c in aa], dtype=object)[:, None]
        == np.array([b.key(c) for c in bb], dtype=object)[None, :]
    )
    score = 0.64 * proximity + 0.12 * size_match + 0.07 * shape_match + 0.17 * label_match
    pairs = anchors + [(left[i], right[j]) for i, j in _assignment(score, 0.44)]
    return [(a.nodes[i], b.nodes[j]) for i, j in pairs]


def _endpoint_matrix(a: CanonicalGraph, b: CanonicalGraph, side_a: str, side_b: str, node_map: dict, near: float):
    terminals_a = [node_map.get(getattr(c, side_a), -1) for c in a.edges]
    terminals_b = [getattr(c, side_b) for c in b.edges]
    bound = np.array(terminals_a, dtype=object)[:, None] == np.array(terminals_b, dtype=object)[None, :]
    points_a = np.array([a.endpoint(c, side_a) or (np.inf, np.inf) for c in a.edges], dtype=np.float64)
    points_b = np.array([b.endpoint(c, side_b) or (np.inf, np.inf) for c in b.edges], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        gap = np.linalg.norm(points_a[:, None] - points_b[None, :], axis=2)
    geom = np.maximum(0.0, 1.0 - np.nan_to_num(gap, nan=np.inf, posinf=np.inf) / near)
    return np.maximum(bound.astype(np.float64), 0.92 * geom)


def _match_edges(a: CanonicalGraph, b: CanonicalGraph, node_map: dict, near: float):
    if not a.edges or not b.edges:
        return []
    forward = sum(_endpoint_matrix(a, b, s, s, node_map, near * 2.0) for s in ("source", "target"))
    reverse = sum(
        _endpoint_matrix(a, b, x, y, node_map, near * 2.0)
        for x, y in (("source", "target"), ("target", "source"))
    )
    la = np.array([a.labels[c.uid] for c in a.edges], dtype=object)
    lb = np.array([b.labels[c.uid] for c in b.edges], dtype=object)
    labels = (la[:, None] == lb[None, :]) & (la[:, None] != "")
    styles = (
        np.array([a.key(c) for c in a.edges], dtype=object)[:, None]
        == np.array([b.key(c) for c in b.edges], dtype=object)[None, :]
    )
    score = 0.41 * np.maximum(forward, 0.91 * reverse) + 0.12 * labels + 0.06 * styles
    return [(a.edges[i], b.edges[j]) for i, j in _assignment(score, 0.43)]


def _point_changed(p1, p2, tol: float) -> bool:
    return (p1 is None) != (p2 is None) or (p1 is not None and p2 is not None and dist(p1, p2) > tol)


def _bound_changed(a: CanonicalGraph, b: CanonicalGraph, x, y, side: str, mapping: dict, tol: float) -> bool:
    tx, ty = getattr(x, side), getattr(y, side)
    if tx is not None or ty is not None:
        return mapping.get(tx, ABSENT) != ty
    xp = a.explicit(x, getattr(x.geometry, f"{side}_point", None) if x.geometry else None)
    yp = b.explicit(y, getattr(y.geometry, f"{side}_point", None) if y.geometry else None)
    return _point_changed(xp, yp, tol)


def _routes_changed(a: CanonicalGraph, b: CanonicalGraph, x, y, tol: float) -> bool:
    pts_x = [a.explicit(x, p) for p in (x.geometry.points if x.geometry else ())]
    pts_y = [b.explicit(y, p) for p in (y.geometry.points if y.geometry else ())]
    if len(pts_x) != len(pts_y):
        return True
    return any(_point_changed(p1, p2, tol) for p1, p2 in zip(pts_x, pts_y))


def _parse_hex_rgb(val: Any) -> tuple[int, int, int] | None:
    if not isinstance(val, str):
        return None
    s = val.strip().lower()
    if s.startswith("#"):
        s = s[1:]
    if len(s) == 3 and all(c in "0123456789abcdef" for c in s):
        s = "".join(c * 2 for c in s)
    if len(s) == 6 and all(c in "0123456789abcdef" for c in s):
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    return None


def _linear_decay(err: float, ok_tol: float, zero_tol: float) -> float:
    if err <= ok_tol:
        return 1.0
    if err >= zero_tol:
        return 0.0
    return (zero_tol - err) / max(1e-6, zero_tol - ok_tol)


def _color_score(c1: Any, c2: Any, ok_tol: float = 32.0, zero_tol: float = 140.0) -> float:
    s1 = (str(c1) if c1 is not None else "").strip().lower()
    s2 = (str(c2) if c2 is not None else "").strip().lower()
    if s1 == s2:
        return 1.0
    if s1 in ("", "none", "default") and s2 in ("", "none", "default"):
        return 1.0
    rgb1, rgb2 = _parse_hex_rgb(s1), _parse_hex_rgb(s2)
    if rgb1 is not None and rgb2 is not None:
        return _linear_decay(dist(rgb1, rgb2), ok_tol, zero_tol)
    return 0.0


def _label_score(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    la, lb = a.lower(), b.lower()
    if la == lb:
        return 0.95
    ta, tb = Counter(CJK_WORD_RE.findall(la)), Counter(CJK_WORD_RE.findall(lb))
    if not ta or not tb:
        return 0.0
    overlap = sum((ta & tb).values())
    return (2.0 * overlap) / (sum(ta.values()) + sum(tb.values()))


def _style_score(gold_vis: tuple, pred_vis: tuple, is_vertex: bool) -> float:
    """Original threshold rubric, used only for explicit V0 replay."""
    gs, gv, gc = gold_vis
    ps, pv, pc = pred_vis
    if gv != pv or gc != pc:
        return 0.0
    parts: list[float] = []
    def _num_val(d, k, default):
        try:
            return float(d.get(k, default))
        except Exception:
            return float(default)

    if is_vertex:
        if "fillColor" in gs or "fillColor" in ps:
            parts.append(_color_score(gs.get("fillColor", ""), ps.get("fillColor", "")))
        if "strokeColor" in gs or "strokeColor" in ps:
            parts.append(_color_score(gs.get("strokeColor", ""), ps.get("strokeColor", "")))
        if "fontColor" in gs or "fontColor" in ps:
            parts.append(_color_score(gs.get("fontColor", ""), ps.get("fontColor", "")))
        if "fontSize" in gs or "fontSize" in ps:
            gfs, pfs = _num_val(gs, "fontSize", 12.0), _num_val(ps, "fontSize", 12.0)
            rel_err = abs(gfs - pfs) / max(abs(gfs), 1.0)
            parts.append(_linear_decay(rel_err, 0.15, 0.50))
        if "strokeWidth" in gs or "strokeWidth" in ps:
            gsw, psw = _num_val(gs, "strokeWidth", 1.0), _num_val(ps, "strokeWidth", 1.0)
            parts.append(_linear_decay(abs(gsw - psw), 0.5, 2.0))
        for sk in ("shape", "rounded", "dashed", "fontStyle"):
            if sk in gs or sk in ps:
                parts.append(1.0 if gs.get(sk) == ps.get(sk) else 0.0)
    else:
        if "strokeColor" in gs or "strokeColor" in ps:
            parts.append(_color_score(gs.get("strokeColor", ""), ps.get("strokeColor", "")))
        if "strokeWidth" in gs or "strokeWidth" in ps:
            gsw, psw = _num_val(gs, "strokeWidth", 1.0), _num_val(ps, "strokeWidth", 1.0)
            parts.append(_linear_decay(abs(gsw - psw), 0.5, 2.0))
        for sk in ("dashed", "endArrow", "startArrow"):
            if sk in gs or sk in ps:
                parts.append(1.0 if gs.get(sk) == ps.get(sk) else 0.0)
    return float(sum(parts) / len(parts)) if parts else 1.0


def _box_score(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float], span: float) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    pos_err = max(abs(ax - bx), abs(ay - by)) / max(span, 1.0)
    pos_s = _linear_decay(pos_err, 0.02, 0.15)
    w_err = abs(aw - bw) / max(abs(aw), abs(bw), 1.0)
    h_err = abs(ah - bh) / max(abs(ah), abs(bh), 1.0)
    dim_s = _linear_decay(max(w_err, h_err), 0.08, 0.60)
    return 0.5 * pos_s + 0.5 * dim_s


def _edge_terminal_score(a: CanonicalGraph, b: CanonicalGraph, x, y, side: str, mapping: dict, span: float) -> float:
    tx, ty = getattr(x, side), getattr(y, side)
    if tx is not None and ty is not None and mapping.get(tx, ABSENT) == ty:
        return 1.0
    pa = a.endpoint(x, side)
    pb = b.endpoint(y, side)
    if pa is None and pb is None:
        return 1.0
    if pa is None or pb is None:
        return 0.0
    return _linear_decay(dist(pa, pb) / max(span, 1.0), 0.025, 0.15)


def _edge_route_score(a: CanonicalGraph, b: CanonicalGraph, x, y, span: float) -> float:
    pts_x = [a.explicit(x, p) for p in (x.geometry.points if x.geometry else ())]
    pts_y = [b.explicit(y, p) for p in (y.geometry.points if y.geometry else ())]
    if not pts_x and not pts_y:
        return 1.0
    if len(pts_x) != len(pts_y):
        return 0.0
    errs = [dist(p1, p2) / max(span, 1.0) for p1, p2 in zip(pts_x, pts_y) if p1 is not None and p2 is not None]
    if not errs:
        return 1.0
    return _linear_decay(max(errs), 0.03, 0.15)


def evaluate_canonical_graphs(
    gold_graph: CanonicalGraph,
    pred_graph: CanonicalGraph,
    canvas_size: tuple[float, float],
    *,
    reward_version: str = reward.VERSION,
    include_gold_index: bool = False,
) -> tuple[float, dict[int, float], dict[str, Any]]:
    """Compare predicted canonical graph against canvas-aligned gold canonical graph.

    Pure compiler-level structural evaluation (no visual rendering, no IoU):
      - Vertex score: 0.30 label + 0.35 box (x,y,w,h tolerance) + 0.10 parent + 0.25 style/color tolerance
      - Edge score:   0.50 terminals + 0.15 label + 0.15 route + 0.20 style/color tolerance
    """
    span = max(float(canvas_size[0]), float(canvas_size[1]), 1.0)
    near = max(24.0, 0.06 * span)
    if reward_version not in ("V0", reward.VERSION):
        raise ValueError(f"Unknown reward version: {reward_version}")
    sizes = (reward.SizeStats(gold_graph.style_scale, pred_graph.style_scale)
             if reward_version == reward.VERSION else None)

    node_pairs = _match_nodes(gold_graph, pred_graph, near)
    mapping = {x.uid: y.uid for x, y in node_pairs}
    edge_pairs = _match_edges(gold_graph, pred_graph, mapping, near)
    mapping.update({x.uid: y.uid for x, y in edge_pairs})
    mapping[None] = None

    uid_correct: dict[int, float] = {c.uid: 0.0 for c in pred_graph.nodes + pred_graph.edges}
    score_sum = 0.0
    matched_correct = 0
    changed_objects = 0
    box_scores: list[float] = []
    style_scores: list[float] = []
    label_scores: list[float] = []

    for x, y in node_pairs + edge_pairs:
        l_s = _label_score(gold_graph.labels[x.uid], pred_graph.labels[y.uid])
        if sizes is None:
            s_s = _style_score(gold_graph.visible_style(x), pred_graph.visible_style(y), x.kind == ir.VERTEX)
        else:
            s_s = reward.style_score(gold_graph, pred_graph, x, y, sizes, _color_score)
        label_scores.append(l_s)
        style_scores.append(s_s)
        if x.kind == ir.VERTEX:
            b_s = _box_score(gold_graph.box(x), pred_graph.box(y), span)
            p_s = 1.0 if mapping.get(gold_graph.parent(x), ABSENT) == pred_graph.parent(y) else 0.0
            box_scores.append(b_s)
            obj_score = 0.30 * l_s + 0.35 * b_s + 0.10 * p_s + 0.25 * s_s
        else:
            t_s = 0.5 * (
                _edge_terminal_score(gold_graph, pred_graph, x, y, "source", mapping, span)
                + _edge_terminal_score(gold_graph, pred_graph, x, y, "target", mapping, span)
            )
            r_s = _edge_route_score(gold_graph, pred_graph, x, y, span)
            obj_score = 0.50 * t_s + 0.15 * l_s + 0.15 * r_s + 0.20 * s_s

        uid_correct[y.uid] = float(obj_score)
        score_sum += obj_score
        if obj_score >= 0.85:
            matched_correct += 1
        else:
            changed_objects += 1

    target_objects = len(gold_graph.nodes) + len(gold_graph.edges)
    pred_objects = len(pred_graph.nodes) + len(pred_graph.edges)
    matched_objects = len(node_pairs) + len(edge_pairs)
    extra_objects = pred_objects - matched_objects
    missing_objects = target_objects - matched_objects
    denom = max(1, target_objects)
    raw_base = (score_sum - 0.5 * missing_objects - 0.15 * extra_objects) / denom
    base_score = float(max(-0.5, min(1.0, raw_base)))
    recall_score = float(max(-0.5, min(1.0, (matched_objects - 0.5 * missing_objects - 0.15 * extra_objects) / denom)))

    stats = {
        "target_objects": target_objects,
        "pred_objects": pred_objects,
        "matched_objects": matched_objects,
        "matched_correct": matched_correct,
        "changed_objects": changed_objects,
        "missing_objects": missing_objects,
        "extra_objects": extra_objects,
        "missing_ratio": float(missing_objects / max(1, target_objects)),
        "recall_score": recall_score,
        "base_score": base_score,
        "box_score": float(sum(box_scores) / len(box_scores)) if box_scores else 0.0,
        "style_score": float(sum(style_scores) / len(style_scores)) if style_scores else 0.0,
        "label_score": float(sum(label_scores) / len(label_scores)) if label_scores else 0.0,
    }
    if sizes is not None:
        stats.update(sizes.summary())
    coverage = matched_objects / denom
    stats.update(reward_version=reward_version, coverage=coverage, r_style=stats["style_score"] * coverage)
    if include_gold_index:
        # Stable target order for per-component feedback across different completions.
        ordinal = {x.uid: i for i, x in enumerate(gold_graph.nodes + gold_graph.edges)}
        stats["gold_index"] = {y.uid: ordinal[x.uid] for x, y in node_pairs + edge_pairs}
    return base_score, uid_correct, stats

def build_orig_id_correct_map(compiled, pred_graph: CanonicalGraph, uid_correct: dict[int, float]) -> dict[str, float]:
    """Map compiled cell.uid -> original JSONL 'id' string using compiled.source_map."""
    name_to_orig: dict[str, str] = {}
    smap = getattr(compiled, "source_map", None) or {}
    pages = smap.get("pages") or []
    if pages and isinstance(pages[0], dict):
        for entry in pages[0].get("cells") or []:
            if "id" in entry and entry.get("original_id") is not None:
                name_to_orig[str(entry["id"])] = str(entry["original_id"])

    out: dict[str, float] = {}
    for cell in pred_graph.nodes + pred_graph.edges:
        val = uid_correct.get(cell.uid, 0.0)
        orig_id = name_to_orig.get(str(cell.name), str(cell.name))
        out[orig_id] = val
    return out


def is_high_quality_thinking(think_text: str, think_repeat_closed: bool, base_score: float) -> bool:
    """Deterministic, CJK-aware, anti-hacking check for +0.05 thinking quality bonus.

    Gated on base_score > 0.0 so empty/zero-accuracy diagrams cannot farm the bonus.
    """
    if think_repeat_closed or base_score <= 0.0:
        return False
    cleaned = think_text.strip()
    if len(cleaned) < 48:
        return False
    units = CJK_WORD_RE.findall(cleaned.lower())
    if len(units) < 20:
        return False
    # 6-gram lexical diversity (tolerates legitimate structured node descriptions)
    n = 6
    if len(units) <= n:
        return True
    ngrams = [tuple(units[i : i + n]) for i in range(len(units) - n + 1)]
    unique_ratio = len(set(ngrams)) / len(ngrams)
    return unique_ratio >= 0.50


def map_ir_lines_to_token_spans(
    gen_ids: list[int],
    tokenizer,
    end_think_id: int,
    eos_token_ids: set[int] | None = None,
    nl_token_cache: dict[int, bool] | None = None,
) -> list[tuple[int, int, str]]:
    """O(T), UTF-8-exact mapping of each JSONL line after </think> to [start_tok, end_tok).

    Because '\n' (0x0A) is ASCII and can never appear inside a multi-byte UTF-8
    sequence, scanning single tokens for '\n' and decoding contiguous line slices
    is both O(T) and 100% lossless for split UTF-8 characters.
    """
    if end_think_id in gen_ids:
        ans_start = gen_ids.index(end_think_id) + 1
    else:
        return []

    ans_end = len(gen_ids)
    if eos_token_ids:
        while ans_end > ans_start and gen_ids[ans_end - 1] in eos_token_ids:
            ans_end -= 1
    if ans_start >= ans_end:
        return []

    cache = nl_token_cache if nl_token_cache is not None else {}

    def has_nl(tid: int) -> bool:
        v = cache.get(tid)
        if v is None:
            v = "\n" in tokenizer.decode([tid], skip_special_tokens=False)
            cache[tid] = v
        return v

    spans: list[tuple[int, int, str]] = []
    line_start = ans_start
    carry_prefix = ""

    for abs_idx in range(ans_start, ans_end):
        if has_nl(gen_ids[abs_idx]):
            decoded = carry_prefix + tokenizer.decode(
                gen_ids[line_start : abs_idx + 1], skip_special_tokens=True
            )
            parts = decoded.split("\n")
            for finished in parts[:-1]:
                stripped = finished.strip()
                if stripped:
                    spans.append((line_start, abs_idx + 1, stripped))
            carry_prefix = parts[-1]
            line_start = abs_idx + 1

    if line_start < ans_end or carry_prefix.strip():
        tail_decoded = carry_prefix + (
            tokenizer.decode(gen_ids[line_start:ans_end], skip_special_tokens=True)
            if line_start < ans_end
            else ""
        )
        stripped = tail_decoded.strip()
        if stripped:
            s_idx = line_start if line_start < ans_end else max(ans_start, ans_end - 1)
            spans.append((s_idx, ans_end, stripped))

    return spans


@dataclass
class RolloutRewardResult:
    compiled: bool
    global_reward: float
    # Per-object-line spans: list of (start_tok, end_tok, reward_0_or_1)
    seg_spans: list[tuple[int, int, float]]
    stats: dict[str, Any]


def score_rollout(
    gen_ids: list[int],
    raw_output: str,
    stop_reason: str,
    think_repeat_closed: bool,
    gold_graph: CanonicalGraph,
    canvas_size: tuple[float, float],
    tokenizer,
    end_think_id: int,
    eos_token_ids: set[int] | None = None,
    nl_token_cache: dict[int, bool] | None = None,
    *,
    reward_version: str = reward.VERSION,
) -> RolloutRewardResult:
    """Compute hybrid global + per-IR-line rubric reward for one rollout."""
    # 1. Hard gate: loop cut / max_tokens / missing </think>
    if stop_reason != "eos" or "</think>" not in raw_output:
        return RolloutRewardResult(
            compiled=False,
            global_reward=FAIL_REWARD,
            seg_spans=[],
            stats={"fail_reason": f"stop={stop_reason}"},
        )

    think_part, answer_part = raw_output.split("</think>", 1)
    ir_text = answer_part.strip()
    if not ir_text:
        return RolloutRewardResult(
            compiled=False,
            global_reward=FAIL_REWARD,
            seg_spans=[],
            stats={"fail_reason": "empty_answer"},
        )

    # 2. Compile & canonicalize predicted IR (emit_jsonl=False avoids redundant round-trip)
    try:
        compiled = compile_ir_jsonl(ir_text, emit_jsonl=False)
        if not all(compiled.report.get("checks", {}).values()):
            return RolloutRewardResult(
                compiled=False,
                global_reward=FAIL_REWARD,
                seg_spans=[],
                stats={"fail_reason": "compiler_checks_failed"},
            )
        pred_page = compiled.document.pages[0] if compiled.document.pages else None
        if pred_page is None:
            return RolloutRewardResult(
                compiled=False,
                global_reward=FAIL_REWARD,
                seg_spans=[],
                stats={"fail_reason": "empty_document"},
            )
        pred_graph = CanonicalGraph(pred_page)
        # Editable diagram gate: must contain at least 1 vertex (prevents empty-canvas hacking)
        if not pred_graph.nodes:
            return RolloutRewardResult(
                compiled=False,
                global_reward=FAIL_REWARD,
                seg_spans=[],
                stats={"fail_reason": "no_vertices"},
            )
    except Exception as exc:
        return RolloutRewardResult(
            compiled=False,
            global_reward=FAIL_REWARD,
            seg_spans=[],
            stats={"fail_reason": f"compile_error:{type(exc).__name__}"},
        )

    # 3. Canonical graph matching against Gold IR
    base_score, uid_correct, stats = evaluate_canonical_graphs(
        gold_graph, pred_graph, canvas_size, reward_version=reward_version
    )
    orig_id_correct = build_orig_id_correct_map(compiled, pred_graph, uid_correct)

    think_bonus = (
        THINK_BONUS if is_high_quality_thinking(think_part, think_repeat_closed, base_score) else 0.0
    )
    global_reward = float(base_score + think_bonus)
    stats["think_bonus"] = think_bonus
    stats["global_reward"] = global_reward

    # 4. Map per-object correctness (0.0 or 1.0) back to exact JSONL token spans
    line_spans = map_ir_lines_to_token_spans(
        gen_ids, tokenizer, end_think_id, eos_token_ids=eos_token_ids, nl_token_cache=nl_token_cache
    )
    seg_spans: list[tuple[int, int, float]] = []
    for s_tok, e_tok, line_str in line_spans:
        try:
            obj = json.loads(line_str)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        uid = obj.get("id")
        if uid is not None and str(uid) in orig_id_correct:
            seg_spans.append((s_tok, e_tok, float(orig_id_correct[str(uid)])))

    stats["mapped_ir_lines"] = len(seg_spans)
    return RolloutRewardResult(
        compiled=True,
        global_reward=global_reward,
        seg_spans=seg_spans,
        stats=stats,
    )


def compile_gold_drawio(
    drawio_path: str,
    target_canvas: tuple[float, float] | list[int] | None = None,
) -> tuple[CanonicalGraph | None, tuple[float, float]]:
    """Compile a Gold .drawio XML file into a CanonicalGraph aligned to target_canvas (image WxH)."""
    try:
        with open(drawio_path, "rb") as f:
            return compile_gold_bytes(f.read(), target_canvas)
    except OSError:
        return None, (1000.0, 1000.0)


def compile_gold_bytes(data, target_canvas=None):
    """The hash-checked XML path and the file path share the exact same alignment."""
    try:
        compiled = compile_bytes(data)
        if not all(compiled.report.get("checks", {}).values()) or not compiled.document.pages:
            return None, (1000.0, 1000.0)
        page = compiled.document.pages[0]
        attrs = dict(getattr(page, "model_attrs", ()) or ())
        if target_canvas and len(target_canvas) == 2 and float(target_canvas[0]) > 0 and float(target_canvas[1]) > 0:
            w, h = float(target_canvas[0]), float(target_canvas[1])
        else:
            w = float(attrs.get("pageWidth") or 1000.0)
            h = float(attrs.get("pageHeight") or 1000.0)
        graph = CanonicalGraph(page)
        graph.align_to_canvas(w, h)
        return graph, (w, h)
    except Exception:
        return None, (1000.0, 1000.0)
