"""Detect stalled JSONL output without discarding object geometry or topology."""

from __future__ import annotations
import json, math, re
from collections import deque
from decimal import Decimal, InvalidOperation

_ID = re.compile(r'"id"\s*:\s*"[^"]*"')


def _xy(value):
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = value[:2]
    elif isinstance(value, dict):
        x, y = value.get("x"), value.get("y")
    else:
        return None
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError, OverflowError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _points(item):
    for key in ("g", "sp", "tp"):
        pt = _xy(item.get(key))
        if pt is not None:
            yield pt
    pt = _xy(item)
    if pt is not None:
        yield pt
    way = item.get("w")
    if isinstance(way, list):
        for p in way:
            pt = _xy(p)
            if pt is not None:
                yield pt


def _canon(value, geometry=False):
    if isinstance(value, list):
        return tuple(_canon(x, geometry) for x in value)
    if isinstance(value, dict):
        return tuple(
            (k, _canon(v, geometry or k in ("g", "sp", "tp", "w", "x", "y")))
            for k, v in sorted(value.items())
        )
    if geometry and not isinstance(value, bool) and isinstance(value, (int, float, str)):
        try:
            num = Decimal(str(value))
            if num.is_finite() and -1000 < num.adjusted() < 1000:
                return num
        except (ValueError, InvalidOperation):
            pass
    return value


def overlong_loop(line):
    # Coordinates, waypoints, styles and text can legitimately take many KB.
    # Do not use their line length as a stopping condition by itself.
    if len(line) <= 2048:
        return False
    if line.startswith("{"):
        try:
            obj, end = json.JSONDecoder().raw_decode(line)
        except (ValueError, RecursionError):
            pass
        else:
            # A finished valid object is progress. Repeated concatenated JSON
            # objects without delimiters cannot be submitted to the JSONL parser.
            rest = line[end:].lstrip()
            if not rest:
                return False
            if rest.startswith("{") and line[end:].count("}{") >= 4:
                return True
    if line.startswith("[{") and line.count("\\n{") >= 5 and line.count('\\"id\\"') >= 5:
        return True
    # Evidence of a genuine within-line loop, including a repeated-character run.
    # A periodic suffix is detected at arbitrary phase, without removing numbers.
    # Regular HTML cells, inline images and decorative glyphs carry structure
    # even when the same short motif appears in a long partial JSON string.
    # Demand a substantially longer stalled suffix for these encodings.
    embedded = "data:image/" in line or "<table" in line or "<td" in line
    for p in range(1, 385):
        width = max(144, 5 * p)
        if line[-width:-p] != line[-width + p :]:
            continue
        unit = line[-p:]
        decorative = sum(c.isspace() for c in unit) >= 0.5 * p and any(not c.isspace() for c in unit)
        if not (embedded or decorative):
            return True
        width = max(4096, 12 * p)
        if len(line) >= width and line[-width:-p] == line[-width + p :]:
            return True
    return False


def detect_stage2_ir_loop(ir_part: str, canvas: list[int] | None = None) -> tuple[bool, str]:
    # JSONL. Work on the same bounded tail at each ~384-character stream check.
    # A changing parent, endpoint, label, style, coordinate or route is still progress.
    tail = ir_part.rsplit("\n", 41)
    if len(tail) == 42:
        tail = tail[1:]
    lines = [v.strip() for v in tail if v.strip()][-40:]
    if not lines:
        return False, ""
    if any(len(s) > 2048 and overlong_loop(s) for s in lines[-8:]):
        return True, "ir_overlong_line"
    xy = _xy(canvas)
    if not xy or min(xy) <= 0:
        xy = (1000.0, 1000.0)
    w, h = xy
    drift = 0
    recent = deque(maxlen=12)
    for i, line in enumerate(lines):
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            if i == len(lines) - 1 and not ir_part.endswith("\n"):
                break
            obj = None
        if isinstance(obj, dict):
            pts = _points(obj)
            outside = any(x < -0.5 * w or x > 1.8 * w or y < -0.5 * h or y > 1.8 * h for x, y in pts)
            obj.pop("id", None)
            try:
                key = _canon(obj) if obj else ("empty",)
            except RecursionError:
                key = line
        else:
            outside = False
            key = _ID.sub('"id":"#"', line)
        if i >= len(lines) - 16:
            drift = drift + 1 if outside else 0
            if drift >= 6:
                return True, "ir_coord_drift_oob"
        recent.append(key)
        if len(recent) == 12 and any(
            all(recent[t] == recent[t - period] for t in range(period, 12)) for period in (1, 2, 3, 4)
        ):
            return True, "ir_repeat_sig_streak"
    return False, ""
