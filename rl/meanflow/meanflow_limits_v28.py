"""Evidence of an indefinitely extrapolated sequence of coordinates during thinking only."""

from __future__ import annotations
import math, re

_COORD = re.compile(
    r"^(\s*(?:[-*•]\s+)?[A-Za-z_\u3400-\u9fff]{0,16}\s*)(\d{1,9})?(\s*[:=]?\s*[\[(]\s*)([+-]?\d{1,9})(\s*[,，]\s*)([+-]?\d{1,9})(\s*[\])]\s*)$"
)
WIDTH = 24


def thinking_drift(text, canvas):
    # Do not use this rule in the answer stage or after a real close.
    if "</think>" in text or not isinstance(canvas, (list, tuple)) or len(canvas) != 2:
        return False
    try:
        w, h = map(float, canvas)
    except (ValueError, TypeError, OverflowError):
        return False
    if min(w, h) <= 0 or not math.isfinite(w + h):
        return False
    tail = text.rsplit("\n", WIDTH + 1)[:-1]
    if len(tail) < WIDTH:
        return False
    previous = pattern = delta = None
    for line in tail[-WIDTH:]:
        if len(line) > 100:
            return False
        parsed = _COORD.fullmatch(line)
        if not parsed:
            return False
        form = parsed.group(1, 3, 5, 7) + (parsed.group(2) is not None,)
        if pattern is not None and pattern != form:
            return False
        pattern = form
        x, y = map(int, parsed.group(4, 6))
        i = int(parsed.group(2)) if parsed.group(2) is not None else None
        # Both axes must diverge away from the frame. An in-frame grid or
        # even an entire out-of-bounds row with a fixed ordinate is exempt.
        if not ((x > 2 * w or x < -w) and (y > 2 * h or y < -h)):
            return False
        if previous is not None:
            nxt = (i - previous[0] if i is not None else 1, x - previous[1], y - previous[2])
            if nxt[0] != 1 or nxt[1] * x <= 0 or nxt[2] * y <= 0:
                return False
            if delta is not None and delta != nxt:
                return False
            delta = nxt
        previous = i, x, y
    return True
