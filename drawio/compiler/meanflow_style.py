"""Resolve size-bearing styles from compiled IR, without changing the document.

The subset below follows draw.io 32.6.1 styles/default.xml, mxStylesheet,
mxCellRenderer and mxConnector. Values here are in document units. Projection
to the scoring canvas belongs to the graph, never to the compiler emitter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from math import cos, isfinite, radians, sin

from . import ir

_VERTEX = {"fontSize": "12", "shape": "label", "strokeColor": "default"}
_EDGE = {"fontSize": "11", "shape": "connector", "strokeColor": "default", "endArrow": "classic"}
_NAMED = {
    "defaultVertex": _VERTEX,
    "defaultEdge": _EDGE,
    "text": {"strokeColor": "none"},
    "group": {"strokeColor": "none"},
    "edgeLabel": {"fontSize": "11", "strokeColor": "none"},
    "swimlane": {"shape": "swimlane", "fontSize": "12"},
    "line": {"shape": "line", "strokeWidth": "4"},
    **{k: {"shape": k} for k in ("ellipse", "rhombus", "triangle", "arrow", "image")},
    "roundImage": {"shape": "image"},
    "rhombusImage": {"shape": "image"},
}
for _color in ("gray", "blue", "green", "turquoise", "yellow", "orange", "red", "pink", "purple"):
    _NAMED[_color] = _NAMED["plain-" + _color] = {"strokeColor": "default"}

# Registered mxMarker factories. Unregistered names paint no marker.
_MARKERS = frozenset(
    [
        "classic",
        "classicThin",
        "block",
        "blockThin",
        "open",
        "openThin",
        "oval",
        "baseDash",
        "doubleBlock",
        "diamond",
        "diamondThin",
        "manyOptional",
        "dash",
        "box",
        "cross",
        "circle",
        "circlePlus",
        "halfCircle",
        "async",
        "openAsync",
        "mermaidExtension",
        "mermaidDiamond",
    ]
)
_MARKER_SIZE = 6.0
_ARROW_SIZE = 30.0
_CSS = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)([a-z%]*)")
_ABSOLUTE = {"px": 1.0, "pt": 96 / 72, "pc": 16.0, "in": 96.0, "mm": 96 / 25.4, "cm": 96 / 2.54, "rem": 16.0}
_VOID = frozenset(
    [
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    ]
)


def positive(value):
    try:
        x = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return x if isfinite(x) and x > 0 else None


def _css_size(value, parent):
    if value in ("inherit", "unset"):
        return parent, True
    match = _CSS.fullmatch(value)
    if not match:
        return None, False
    number, unit = match.groups()
    scale = _ABSOLUTE.get(unit)
    if unit in ("em", "%") and parent:
        scale = parent / (100 if unit == "%" else 1)
    return (positive(float(number) * scale) if scale else None), unit in ("em", "%")


def _declarations(style):
    result, important = {}, set()
    for rule in style.lower().split(";"):
        key, sep, value = rule.partition(":")
        key, value = key.strip(), value.strip()
        if not sep:
            continue
        if value.endswith("!important"):
            important.add(key)
            value = value[:-10].strip()
        elif key in important:
            continue
        result[key] = value
    return result


class _Label(HTMLParser):
    """Inherit sizes down the element stack. Splitting a span creates no weight."""

    def __init__(self, base, defaulted):
        super().__init__(convert_charrefs=True)
        self.stack = [("", base, defaulted, False)]
        self.runs = []

    def handle_starttag(self, tag, attrs):
        if tag in _VOID:
            return
        _, size, defaulted, hidden = self.stack[-1]
        attrs = dict(attrs)
        css = _declarations(attrs.get("style") or "")
        hidden = (
            hidden
            or tag in ("style", "script", "template")
            or "hidden" in attrs
            or css.get("display") == "none"
            or css.get("visibility") in ("hidden", "collapse")
            or not positive(css.get("opacity", 1))
            or css.get("color") == "transparent"
        )
        if "font-size" in css:
            size, inherited = _css_size(css["font-size"], size)
            defaulted = defaulted and inherited
        elif "font" in css:
            # An unresolved font shorthand may override the inherited size.
            size, defaulted = None, False
        elif tag == "font" and "size" in attrs:
            value = (attrs["size"] or "").strip()
            size = None
            if re.fullmatch(r"[+-]?\d{1,3}", value):
                index = int(value) + (3 if value.startswith(("+", "-")) else 0)
                size = (10.0, 13.0, 16.0, 18.0, 24.0, 32.0, 48.0)[min(7, max(1, index)) - 1]
            defaulted = False
        elif tag in ("sub", "sup", "small", "big") and size:
            size = size * 1.2 if tag == "big" else size / 1.2
        self.stack.append((tag, size, defaulted, hidden))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        _, size, defaulted, hidden = self.stack[-1]
        text = "".join(data.split())
        if text and not hidden:
            self.runs.append((text, size, defaulted))


@dataclass(frozen=True, slots=True)
class Dimension:
    value: float | None
    defaulted: bool
    unresolved: str = "invalid_number"


@dataclass(slots=True)
class EffectiveStyle:
    text: str
    fonts: tuple[Dimension, ...]
    stroke: Dimension | None
    markers: dict[str, tuple[str, Dimension]]
    shape: str | None = None


def _cascade(cell):
    tokens = cell.style or ()
    vertex = cell.kind == ir.VERTEX
    values = {} if tokens and tokens[0] == (None, "") else (_VERTEX if vertex else _EDGE).copy()
    explicit = set()
    for key, value in tokens:
        if key is None:
            named = _NAMED.get(value, {})
            values.update(named)
            explicit.difference_update(named)
        elif value == "none":
            values.pop(key, None)
            explicit.discard(key)
        else:
            values[key] = value
            explicit.add(key)
    return values, explicit


def _fonts(cell, styles, explicit):
    label = cell.label or ""
    if (
        not label
        or styles.get("noLabel") == "1"
        or not positive(styles.get("textOpacity", 100))
        or styles.get("fontColor") == "transparent"
    ):
        return "", ()
    size = positive(styles.get("fontSize", 11))
    defaulted = "fontSize" not in explicit
    if size is None or styles.get("html") != "1" or ("<" not in label and "&" not in label):
        text = "".join(label.split())
        return text, (Dimension(size, defaulted),) * len(text)
    parser = _Label(size, defaulted)
    try:
        parser.feed(label)
        parser.close()
    except (AssertionError, ValueError):
        # A malformed HTML declaration must not change the XML compile gate.
        return label, (Dimension(None, False, "html"),) * len(label)
    text = "".join(chunk for chunk, _, _ in parser.runs)
    fonts = []
    for chunk, value, implicit in parser.runs:
        fonts.extend([Dimension(value, implicit, "html")] * len(chunk))
    return text, tuple(fonts)


def _hidden(cell, cells):
    if not cell.visible:
        return True
    parent = cells.get(cell.parent)
    while parent:
        if not parent.visible or parent.collapsed:
            return True
        parent = cells.get(parent.parent)
    return False


def canvas_scale(graph, target_w, target_h):
    """Estimate image pixels per document unit before graph alignment.

    Do not fit relative edge labels as boxes at (0, 0). Rotation changes
    painted bounds. The legacy matcher still gets its original transform.
    """
    xs, ys = [], []
    for cell in graph.nodes:
        parent = graph.cells.get(cell.parent)
        if (parent and parent.kind == ir.EDGE) or _hidden(cell, graph.cells):
            continue
        x, y, w, h = graph.box(cell)
        if not w and not h:
            continue
        try:
            angle = float(graph.style[cell.uid].get("rotation", 0))
        except (TypeError, ValueError):
            angle = 0.0
        if angle and isfinite(angle):
            c, s = abs(cos(radians(angle))), abs(sin(radians(angle)))
            width, height = w * c + h * s, w * s + h * c
            x, y = x + (w - width) / 2, y + (h - height) / 2
            w, h = width, height
        xs.extend((x, x + w))
        ys.extend((y, y + h))
    if not xs:
        return 1.0
    width, height = max(1.0, max(xs) - min(xs)), max(1.0, max(ys) - min(ys))
    if width <= target_w * 1.02 and height <= target_h * 1.02:
        return 1.0
    return min(target_w / width, target_h / height)


def effective_style(cell, cells):
    """Resolve visibility and dimensions; absent, invalid and implicit are distinct."""
    styles, explicit = _cascade(cell)
    parent = cells.get(cell.parent)
    if parent and any(styles.get(k) == "inherit" for k in ("fontSize", "strokeColor", "fontColor")):
        inherited, _ = _cascade(parent)
        for key in ("fontSize", "strokeColor", "fontColor"):
            if styles.get(key) == "inherit":
                styles[key] = inherited.get(key)
    if _hidden(cell, cells):
        return EffectiveStyle("", (), None, {})

    text, fonts = _fonts(cell, styles, explicit)
    kind = styles.get("shape")
    color = styles.get("imageBorder" if kind == "image" else "strokeColor")
    opaque = positive(styles.get("opacity", 100))
    stroke = None
    if (
        opaque
        and positive(styles.get("strokeOpacity", 100))
        and color not in (None, "", "none", "transparent")
    ):
        stroke = Dimension(positive(styles.get("strokeWidth", 1)), "strokeWidth" not in explicit)
    markers = {}
    # A swimlane header, a vertex arrow, an open link and a fixed mxArrow
    # do not use connector marker sizes. flexArrow can also be fill-only.
    flex = kind == "flexArrow"
    filled = (
        flex
        and opaque
        and positive(styles.get("fillOpacity", 100))
        and styles.get("fillColor") not in (None, "none", "transparent")
    )
    if cell.kind == ir.EDGE and (stroke or filled) and kind in ("connector", "flexArrow", None):
        for side in ("start", "end"):
            arrow = styles.get(side + "Arrow")
            if not arrow or (not flex and arrow not in _MARKERS):
                continue
            key = side + "Size"
            fallback = _ARROW_SIZE / 5 if flex else _MARKER_SIZE
            size = positive(styles.get(key, fallback))
            if flex and size:
                size = positive(size * 3)
            markers[side] = (arrow, Dimension(size, key not in explicit))
    return EffectiveStyle(text, fonts, stroke, markers, kind)
