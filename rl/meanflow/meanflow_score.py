"""MeanFlow V3.1, continuous surplus and native visible geometry. Fixed gold visible mass, typed assignment, continuous quality, explicit excess mass."""

import math, html, re
from dataclasses import dataclass
from difflib import SequenceMatcher
import numpy as np
from meanflow_io import verified

verified()
from meanflow_graph_critic import _hungarian_max

VERSION = "V3.1"
VECTORS = {
    "↑": (0, -1),
    "↓": (0, 1),
    "→": (1, 0),
    "←": (-1, 0),
    "↖": (-1, -1),
    "↗": (1, -1),
    "↙": (-1, 1),
    "↘": (1, 1),
}


def unit(v):
    size = math.hypot(*v)
    return tuple(a / size for a in v) if size else (0.0, 0.0)


def angle(a, b):
    return min(1.0, max(0.0, (1 + sum(x * y for x, y in zip(a, b))) / 2))


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def center(b):
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def plain(s):
    s = re.sub(r"<(?:br\b[^>]*|/?(?:p|div))>", " ", s, flags=re.I)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", s)).split())


def ratio(x, y):
    return min(x, y) / max(x, y) if max(x, y) > 0 else 1.0


def similarity(a, b):
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


@dataclass
class Item:
    key: str
    owner: str
    kind: str
    box: tuple
    area: float
    ink: float
    rgb: np.ndarray
    label: str
    style: dict
    shape: str
    ends: tuple = (None, None)
    path: tuple = ()
    heads: tuple = ()
    vec: tuple = ()
    symbol: bool = False
    regions: tuple = ()
    texture: tuple = ()
    text_paint: bool = False
    covered: bool = False
    # Dimensionless paint density, invariant to the gold projection scale.
    # This shape descriptor never enters area weights or surplus costs.
    native_density: float = 0.0
    axis_ratio: float | None = None
    # Physical dimensions before projecting an oriented primitive onto the page.
    intrinsic_size: tuple = ()

    @property
    def arrow(self):
        # Endpoint IDs alone do not turn a visible arrow into a different object.
        # A disk, diamond or a port decoration cannot substitute for a text arrow.
        return (
            self.kind == "edge"
            and len(self.heads) == 1
            and self.heads[0]
            in {
                "glyph",
                "classic",
                "classicThin",
                "block",
                "blockThin",
                "open",
                "openThin",
                "openAsync",
                "async",
            }
        )


def exposed(paints, pixels, dimensions, scale, alphas=None):
    w, h = dimensions
    remaining = np.ones((h, w), dtype=np.float32)
    mats = {}
    for (ident, x, y), rgba in reversed(list(zip(paints, pixels, strict=True))):
        alpha = alphas[ident] if alphas is not None else rgba[:, :, 3].astype(np.float32) / 255
        view = remaining[y : y + len(alpha), x : x + alpha.shape[1]]
        if ident in mats:
            raise ValueError(("duplicate paint", ident))
        mats[ident] = (x, y, alpha * view, rgba)
        view *= 1 - alpha
    v = sum(float(m.sum(dtype=np.float64)) for x, y, m, col in mats.values()) / (scale * scale)
    if abs(v - (1 - remaining).sum(dtype=np.float64) / (scale * scale)) > 1e-5 * w * h:
        raise ArithmeticError("alpha conservation")
    return mats


def contrast_support(delta):
    # One continuous low-contrast response for paint and paper. The slope
    # tends to zero at indistinguishable colours. Ordinary ink keeps full mass.
    # Smoothstep over the bottom 24 of 255 channel levels. A two-level
    # residual on nearly white paper contributes under 2% of a solid fill.
    u = np.minimum(1.0, np.asarray(delta, dtype=np.float32) / 24.0)
    return u * u * (3.0 - 2.0 * u)


def paint_fractions(palette, rgba, alpha, exposed, backing, paper):
    """Unmix a flat fill F and stroke S, using the actual straight-alpha capture.
    RGB = F + t(S-F). Recover t on the best-conditioned channel. Fall back only at samples
    where the palette cannot account for the observed premultiplied bytes, including actual
    gradients, markers or effects absent from the model snapshot.
    """
    a = palette[0][0]
    if len(palette) == 1:
        t = 0.0
        b = a
    else:
        b = palette[1][0]
        k = int(np.abs(b - a).argmax())
        t = np.clip((rgba[:, :, k] - a[k]) / (b[k] - a[k]), 0.0, 1.0)
    # Unpremultiplying eight-bit samples magnifies quantization at small alpha.
    # A single deviant antialiased sample must never switch the whole
    # object to a different estimator. Preserve the existing byte-error
    # budget and use the captured pixel locally when the palette fails.
    fallback = None
    for j in range(3):
        error = np.abs((rgba[:, :, j] - a[j]) - t * (b[j] - a[j]))
        bad = alpha * error > 3.01
        if np.any(bad):
            if fallback is None:
                fallback = bad
            else:
                fallback |= bad
    if len(palette) == 1:
        return (1.0,), fallback
    # On bare paper with no overlay use the native premultiplied colour
    # directly. Reconstructing it from 8-bit unassociated RGBA can introduce
    # a one-level rounding bias along every edge of an otherwise identical box.
    # For any other backing the isolated layer is the reliable observation.
    direct = (alpha > 0) & (exposed == alpha) & (backing == 0)
    observed = (paper[:, :, k].astype(np.float32) - 255.0) - alpha * (a[k] - 255.0)
    np.divide(observed, alpha * (b[k] - a[k]), out=t, where=direct)
    np.clip(t, 0.0, 1.0, out=t)
    # One premultiplied byte is rounded to its nearest integer. A trace
    # smaller than half a byte cannot establish a second pigment. Snapping
    # is per sample and affects only the unresolved fragment, never a
    # neighbouring object or every edge of the same panel.
    span = abs(float(b[k] - a[k])) * alpha
    clear = span > 1.0
    t[clear & (t * span <= 0.5)] = 0.0
    t[clear & ((1.0 - t) * span <= 0.5)] = 1.0
    ambiguous = (alpha > 0) & ~clear
    if ambiguous.any():
        fallback = ambiguous if fallback is None else fallback | ambiguous
    return (1.0 - t, t), fallback


def vector_measure(palette, rgba, alpha, m, backing, patch, support):
    if not palette:
        return None
    frac, fallback = paint_fractions(palette, rgba, alpha, m, backing, patch)
    # Integrate opacity and contrast separately from geometric sample coverage.
    # Apply only to exposed ink on paper. Preserve rendered mixing on backing
    # colours and under other overlays. A covered or blank pixel has zero weight.
    pigment = 0.0
    moments = []
    for ratio, (color, opacity) in zip(frac, palette, strict=True):
        p = ratio * float(contrast_support(255.0 - float(color.min())))
        pigment = pigment + p
        moments.append((p, 255.0 + opacity * (color - 255.0)))
    ratio = np.divide(m, alpha, out=np.zeros_like(m), where=alpha > 0)
    if fallback is not None:
        pigment = np.broadcast_to(pigment, alpha.shape).copy()
        pigment[fallback] = contrast_support(255 - rgba[fallback, :3].min(axis=1))
        ratio[fallback] = 0
    exposed_ink = np.minimum(m * pigment, support)
    weight = ratio * (1.0 - backing) * exposed_ink
    if not np.any(weight):
        return pigment, np.zeros(3)
    correction = -np.einsum("ij,ijk->k", weight, patch, dtype=np.float64)
    if len(moments) == 1:
        correction += weight.sum(dtype=np.float64) * moments[0][1].astype(np.float64)
    else:
        p = np.divide(weight, pigment, out=np.zeros_like(m), where=pigment > 0)
        for part, color in moments:
            correction += np.einsum("ij,ij->", p, part, dtype=np.float64) * color.astype(np.float64)
    return pigment, correction


def on_paper(mats, rgb, palettes=None, intrinsic=None):
    """Attribute ink to its own footprint. White needs a visible substrate underneath.

    The alpha pass stored the paints from front to back. Visit them from the
    paper up, carrying the visible ink coverage of lower surfaces at the *same* coordinates.
    A lower paint can explain white marks only to the extent that some of its
    own ink remains visible. A completely erased surface contributes nothing.
    A dark neighbour outside the footprint cannot change the layer's mass.
    """
    support = contrast_support(255 - rgb.min(axis=2))
    underneath = np.zeros(support.shape, np.float32)
    shifts = {}
    for index, (x, y, m, rgba) in reversed(mats.items()):
        bottom, right = y + m.shape[0], x + m.shape[1]
        view = underneath[y:bottom, x:right]
        alpha = rgba[:, :, 3].astype(np.float32) / 255
        level = 255 - rgba[:, :, :3].min(axis=2)
        palette = palettes.get(index) if palettes is not None else None
        measured = vector_measure(
            palette, rgba, alpha, m, view, rgb[y:bottom, x:right], support[y:bottom, x:right]
        )
        if measured is None:
            pigment = contrast_support(level)
        else:
            pigment, shifts[index] = measured
            if np.ndim(pigment) == 0:
                pigment = np.full_like(alpha, pigment)
        ink = np.minimum(m * pigment, support[y:bottom, x:right])
        total = float(np.einsum("ij,ij->", alpha, pigment, dtype=np.float64))
        if intrinsic is not None:
            # Native geometric exposure is determined by the alpha stack
            # before contrast support. A faint mark on plain paper has
            # 100% exposure regardless of how an 8-bit channel rounds.
            intrinsic[index] = float(m.sum(dtype=np.float64))
        fraction = min(1.0, float(ink.sum(dtype=np.float64)) / total) if total else 0.0
        # Both components are bounded by physical exposure. Do not charge
        # semi-transparent anti-aliasing twice or add two areas for one pixel.
        np.maximum(ink, m * view, out=m)
        # Transport normalized pigment support, not raw brightness. A sliver
        # of a nearly erased panel must never revive a whole white overlay.
        view *= 1.0 - alpha
        if fraction:
            view += alpha * pigment * fraction
    return shifts


def rotate(vec, degrees):
    rad = math.radians(degrees % 360.0)
    c, s = math.cos(rad), math.sin(rad)
    return unit((c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]))


def aspect_axis(w, h):
    # Rescale first to avoid overflowing squared dimensions.
    length = max(w, h)
    if not length:
        return 0.0
    x, y = w / length, h / length
    return (x * x - y * y) / (x * x + y * y)


def painted_box(box, degrees, shape="rectangle"):
    # A rotated ellipse and a rhombus do not fill the corners of the layout box.
    # Use the exact support in each screen direction.
    """Rotate around the editor's centre. Equivalent 90 degree width swaps agree."""
    if not degrees % 180:
        return box
    x, y = center(box)
    c, s = map(abs, rotate((1, 0), degrees))
    if shape == "ellipse":
        w, h = math.hypot(c * box[2], s * box[3]), math.hypot(c * box[3], s * box[2])
    elif shape == "rhombus":
        w, h = max(c * box[2], s * box[3]), max(c * box[3], s * box[2])
    else:
        w = c * box[2] + s * box[3]
        h = c * box[3] + s * box[2]
    return (x - w / 2, y - h / 2, w, h)


def colour_axes(patch, m):
    """Colour change along each axis and signed first moments of a single crop.
    These statistics distinguish horizontal/vertical stripes with identical means.
    Never subtract the two images or align their pixels.
    """
    result = []
    for axis in (0, 1):
        c, a = np.moveaxis(patch, axis, 0), np.moveaxis(m, axis, 0)
        w = np.minimum(a[1:], a[:-1])
        mass = float(w.sum(dtype=np.float64))
        if mass:
            change = np.abs(np.diff(c.astype(np.int16), axis=0))
            result.extend(np.einsum("ij,ijk->k", w, change, dtype=np.float64) / mass)
        else:
            result.extend((0.0, 0.0, 0.0))
        profile = np.einsum("ij,ijk->ik", a, c, dtype=np.float64)
        weights = a.sum(axis=1, dtype=np.float64)
        t = np.arange(len(a), dtype=np.float64) / max(1, len(a) - 1)
        t -= np.average(t, weights=weights)
        result.extend(t @ profile / weights.sum())
    return tuple(result)


"""Exact vector aliases. One native paint remains one paint, regardless of the encoding.
Only a single explicit primitive with compatible draw commands can change its type.
No scores, training parameters, raster IOU or candidate IDs enter this code.
"""

import base64
import binascii
import zlib
from urllib.parse import unquote
from xml.etree import ElementTree as _ET
from functools import lru_cache


def _simple_path(text):
    # The editor uses URI-encoded XML in a raw deflate stream. This is only
    # recognition of short paths. A complex legal drawing keeps its original
    # representation, just as before. No recursive definitions or XML entities.
    if not text.startswith("stencil(") or not text.endswith(")") or len(text) > 16384:
        return
    stream = zlib.decompressobj(-15)
    raw = stream.decompress(base64.b64decode(text[8:-1], validate=True), 32768)
    if not stream.eof or stream.unused_data or stream.unconsumed_tail:
        return
    s = unquote(raw.decode("utf-8"), errors="strict")
    if "<!" in s or "<?" in s or "&" in s or s.count("<") > 48:
        return
    shape = _ET.fromstring(s)
    if (
        shape.tag != "shape"
        or shape.get("aspect", "variable") != "variable"
        or len(shape) != 1
        or shape[0].tag != "foreground"
        or set(shape.attrib) - {"name", "aspect", "w", "h", "strokewidth"}
    ):
        return
    width, height = float(shape.get("w", "100")), float(shape.get("h", "100"))
    if not (0 < width <= 1e7 and 0 < height <= 1e7):
        return
    children = list(shape[0])
    if len(children) < 2:
        return
    path, stroke = children[-2:]
    if any(x.tag not in ("linecap", "linejoin", "miterlimit") or len(x) for x in children[:-2]):
        return
    if len(stroke) or stroke.tag not in ("fill", "stroke", "fillstroke") or path.tag != "path" or path.attrib:
        return
    if any(len(x) for x in path) or len(path) < 2:
        return
    if any((x.text or "").strip() or (x.tail or "").strip() for x in shape.iter()):
        return
    return width, height, list(path), stroke.tag


def _primitive(spec):
    w, h, seq, mode = spec
    if seq[0].tag != "move":
        return
    closed = seq[-1].tag == "close"
    seq = seq[:-1] if closed else seq
    if len(seq) < 2:
        return

    def xy(v, suffix=""):
        point = (float(v.attrib["x" + suffix]) / w, float(v.attrib["y" + suffix]) / h)
        if not all(math.isfinite(t) and -1e-5 <= t <= 1.00001 for t in point):
            raise ValueError
        return point

    def near(a, b):
        return math.dist(a, b) <= 1e-5

    tags = [t.tag for t in seq[1:]]
    if all(t == "line" for t in tags):
        vs = [xy(el) for el in seq]
        if len(vs) == 2 and not closed and mode in ("stroke", "fillstroke"):
            # Do not treat a diagonal, a dot, or a compound path as a box.
            # A horizontal/vertical segment must occupy a complete axis. A
            # zero-sized source axis is often encoded as a 0.01 unit viewport.
            for k in (0, 1):
                a, b = sorted(vs, key=lambda p: p[k])
                off = a[1 - k]
                if (
                    abs(a[k]) < 1e-5
                    and abs(b[k] - 1) < 1e-5
                    and abs(off - b[1 - k]) < 1e-5
                    and (abs(off - 0.5) < 1e-5 or (w, h)[1 - k] <= 0.011)
                ):
                    return ("segment", k, off)
            return
        if not closed:
            return
        if len(vs) > 2 and near(vs[0], vs[-1]):
            vs.pop()
        if len(vs) == 4:
            corners = {(0, 0), (1, 0), (1, 1), (0, 1)}
            canonical = [(round(x), round(y)) for x, y in vs]
            if (
                set(canonical) == corners
                and all(near(p, q) for p, q in zip(vs, canonical))
                and all(
                    (a[0] == b[0]) != (a[1] == b[1]) for a, b in zip(canonical, canonical[1:] + canonical[:1])
                )
            ):
                return ("rectangle",)
            diamond = ((0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5))
            if _cycle(vs, diamond, near):
                return ("rhombus",)
        if len(vs) == 3:
            for base in (
                [(0, 0), (1, 0), (0.5, 1)],
                [(0, 1), (1, 1), (0.5, 0)],
                [(0, 0), (0, 1), (1, 0.5)],
                [(1, 0), (1, 1), (0, 0.5)],
            ):
                if _cycle(vs, base, near):
                    return ("triangle",)
        return
    # Recognise a cubic approximation only when the anchors cover a full
    # ellipse in order AND all controls agree with the tangent construction.
    # Checking bounds or the number of curve commands alone accepts petal paths.
    if closed and len(tags) in (4, 8) and all(t == "curve" for t in tags):
        n = len(tags)
        a = xy(seq[0])
        tilt = math.atan2(a[1] - 0.5, a[0] - 0.5)

        def anchor(t):
            return (0.5 + 0.5 * math.cos(t), 0.5 + 0.5 * math.sin(t))

        if not near(a, anchor(tilt)):
            return
        if abs(math.sin(4 * tilt)) > 1e-4:
            return
        if n == 4 and abs(math.sin(2 * tilt)) > 1e-4:
            return
        for sign in (-1, 1):
            da = sign * 2 * math.pi / n
            dist = 2 * math.tan(da / 4) / 3
            for i, el in enumerate(seq[1:]):
                t = tilt + i * da
                t1 = t + da
                (x, y), (u, v) = anchor(t), anchor(t1)
                p = (x - dist * math.sin(t), y + dist * math.cos(t))
                q = (u + dist * math.sin(t1), v - dist * math.cos(t1))
                if (
                    not near(xy(el, "3"), (u, v))
                    or math.dist(xy(el, "1"), p) > 0.00035
                    or math.dist(xy(el, "2"), q) > 0.00035
                ):
                    break
            else:
                return ("ellipse",)


def _cycle(observed, ideal, near):
    n = len(observed)
    return any(
        all(near(p, ideal[(i + step * j) % n]) for j, p in enumerate(observed))
        for step in (-1, 1)
        for i in range(n)
    )


@lru_cache(maxsize=1024)
def primitive(text):
    if not text.startswith("stencil("):
        return
    try:
        elements = _simple_path(text)
        if elements is not None:
            return _primitive(elements)
    except (ValueError, KeyError, OverflowError, _ET.ParseError, zlib.error, binascii.Error):
        return


def projected_node_box(box, paint, scale):
    """Account for the actual footprint of a stroke without trusting XML widths.

    The paint is the isolated native layer before foreground occlusion.  A
    one-pixel antialiased fringe contributes its fractional coverage, not a
    full pixel.  Normalisation makes uniform opacity independent of extent.
    Keep layout spans when the canvas crops a layer or a shape has holes.
    Visibility and colour continue to use the composited view.
    """
    x, y, w, h = box
    rows, cols = paint.shape[:2]
    if cols <= w * scale and rows <= h * scale:
        return box
    alpha = paint[:, :, 3]
    peak = int(alpha.max()) if alpha.size else 0
    if peak == 0:
        return box

    def span(n, dim, axis):
        if n <= dim * scale:
            return dim
        width = float(alpha.max(axis=axis).sum(dtype=np.float64)) / (scale * peak)
        return max(dim, width)

    u, v = span(cols, w, 0), span(rows, h, 1)
    return (x - (u - w) / 2, y - (v - h) / 2, u, v)


def items(pack):
    meta, pixels, rgb = pack
    scale = meta["transform"]["scale"]
    ox, oy = meta["transform"]["offset"]
    # An authored cell can paint a shape and a label. Canonicalize independently
    # on BOTH sides before assigning any target. Never allocate one reward per XML tag.
    streams = {}
    indexed = []
    for i, ((owner, text), x, y) in enumerate(meta["paints"]):
        indexed.append((i, x, y))
        streams.setdefault(owner, []).append((i, text))
    dims = meta["cfg"]["frame"]["dimensions"]
    # A foreground paint occludes by its native alpha, even when its
    # colour equals that of a paint beneath it. Determine who is in
    # front before attenuating white paper in the final display.
    mats = exposed(indexed, pixels, dims, scale)
    covered = {j for j, (_, _, m, _) in mats.items() if not np.any(m)}
    bases = meta.get("bases", [None] * len(meta["paints"]))
    if len(bases) != len(meta["paints"]):
        raise ValueError("paint basis count")
    eligible = {
        c["id"]
        for c in meta["cells"]
        if c["kind"] in ("vertex", "edge") and c["style"].get("shape") != "image"
    }
    palettes = {
        i: [(np.array(c, np.float32), o) for c, o in a]
        for i, (a, ((owner, txt), _, _)) in enumerate(zip(bases, meta["paints"], strict=True))
        if a and not txt and owner in eligible
    }
    outlines = meta.get("outlines")
    if outlines is not None:
        if len(outlines) != len(meta["paints"]) or any(
            len(x) != 2 or not all(0 <= t <= 1 for t in x) for x in outlines
        ):
            raise ValueError("bad native outline")
    intrinsic = {}
    shifts = on_paper(mats, rgb, palettes, intrinsic)
    result = []
    reserved = {c["id"] for c in meta["cells"]}
    allocated = set()

    def unique(key, owner):
        while key in allocated or (key != owner and key in reserved):
            key += "#"
        allocated.add(key)
        return key

    def collect(cell, channel, is_text):
        if cell["kind"] not in ("vertex", "edge"):
            return
        ident = cell["id"]
        a = cell["style"]
        if channel is not None and outlines is not None:
            corner, gap = outlines[channel]
            # Store measured values with the item, not XML-controlled metadata.
            # A hidden counterpart and deterministic tie order see the same
            # canonical style as the visible matcher.
            a = dict(a, rounded=format(corner, ".17g"), dashed=format(gap, ".17g"))
        # XML escaping has already been resolved by the native model.
        # A plain label may literally contain "<EOS>", "&rarr;" or an inequality.
        label = ""
        if is_text:
            label = plain(cell["label"]) if a.get("html") == "1" else " ".join(cell["label"].split())
        shape = a.get("shape", "label")
        kind = "edge" if cell["kind"] == "edge" else "image" if shape == "image" else "node"
        default = (0, 0, np.zeros((1, 1), np.float32), np.zeros((1, 1, 4), np.uint8))
        x, y, alpha, paint = mats.get(channel, default)
        box = cell["bbox"] or cell["paint_bbox"] or [0, 0, 0, 0]
        box = ((box[0] * scale + ox) / scale, (box[1] * scale + oy) / scale, *box[2:])

        degrees = float(a.get("rotation") or 0) % 360
        intrinsic_size = tuple(box[2:]) if kind == "node" and not is_text else ()
        original_axis = aspect_axis(*intrinsic_size) if intrinsic_size else None
        if is_text:
            kind = "text"
            box = (x / scale, y / scale, alpha.shape[1] / scale, alpha.shape[0] / scale)

        def point(p):
            return p[0] + ox / scale, p[1] + oy / scale

        path = tuple(point(p) for p in (cell["points"] or []) if p is not None) if not is_text else ()
        ends = (cell["source"], cell["target"]) if not is_text else (None, None)
        heads = tuple(a.get(k + "Arrow", "none") for k in ("start", "end"))
        if kind == "node" and shape.startswith("stencil("):
            alias = primitive(shape)
            if alias and alias[0] != "segment":
                shape = alias[0]
                a = dict(a, shape=shape)
            elif (
                alias
                and not degrees
                and a.get("direction", "east") == "east"
                and not any(ends)
                and not path
                and heads == ("none", "none")
            ):
                _, axis, off = alias
                x0, y0, w0, h0 = box
                scale_axis = (w0, h0)[1 - axis]
                # Off-centre lines in a wide viewport can be mirrored. Their
                # flip flags are absent from older native style snapshots.
                if abs(off - 0.5) < 1e-5 or scale_axis <= 0.011:
                    pos = (y0 + off * h0) if axis == 0 else (x0 + off * w0)
                    path = ((x0, pos), (x0 + w0, pos)) if axis == 0 else ((pos, y0), (pos, y0 + h0))
                    kind, shape = "edge", "line"
                    a = dict(a, shape=shape)
        if kind in ("node", "image"):
            box = painted_box(box, degrees, shape)
            if kind == "node" and channel in mats:
                box = projected_node_box(box, paint, scale)
                if degrees % 90 == 0:
                    intrinsic_size = tuple(box[2:]) if degrees % 180 == 0 else tuple(box[2:][::-1])
                    original_axis = aspect_axis(*intrinsic_size)
        if heads[0] != "none" and heads[1] == "none":
            ends = ends[::-1]
            path = path[::-1]
            heads = heads[::-1]
        heads = tuple(h for h in heads if h != "none")
        if path:
            xs, ys = zip(*path)
            box = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        vec = unit(next((sub(path[-1], p) for p in reversed(path[:-1]) if p != path[-1]), (0.0, 0.0)))

        if kind == "node" and shape == "triangle":
            # Native alpha centroid accounts for flipH/flipV and rotated stencils
            # even when those flags are absent from the editor style snapshot.
            ink = paint[:, :, 3]
            if ink.any():
                y_mass, x_mass = ink.sum(axis=1), ink.sum(axis=0)

                def axis(v):
                    return (len(v) - 1) / 2 - float(np.average(np.arange(len(v)), weights=v))

                vec = unit((axis(x_mass), axis(y_mass)))

        def make(key, sl, geom, direction, symbol, sy=None):
            if sy is None:
                sy = slice(0, alpha.shape[0])
            m = alpha[sy, sl]
            ink = paint[sy, sl, 3].astype(np.float32) / 255
            mass = float(m.sum(dtype=np.float64))
            raw = float(ink.sum(dtype=np.float64))
            # Compare actual displayed colour on the visible support, including alpha blending.
            patch = rgb[y + sy.start : y + sy.stop, x + sl.start : x + sl.stop]
            if mass > 0:
                col = np.einsum("ij,ijk->k", m, patch, dtype=np.float64)
                if channel in shifts:
                    col += shifts[channel]
                col = np.clip(col / mass, 0.0, 255.0)
            else:
                col = np.full(3, 255.0)
            # Spatial colour distinguishes gradients with the same mean.
            # Native flat fills retain sub-pixel colour reconstruction.
            # Only this object is used here; there is no reference raster term.
            regions = []
            if mass > 0 and (kind == "image" or (kind == "node" and channel not in palettes)):
                for yy in (slice(0, len(m) // 2), slice(len(m) // 2, None)):
                    for xx in (slice(0, m.shape[1] // 2), slice(m.shape[1] // 2, None)):
                        weights = m[yy, xx]
                        v = float(weights.sum(dtype=np.float64))
                        c = np.einsum("ij,ijk->k", weights, patch[yy, xx], dtype=np.float64) / v if v else col
                        # Colour spread prevents a uniform patch from copying a multicolour logo's mean.
                        if v:
                            delta = patch[yy, xx] - c
                            sigma = np.sqrt(
                                np.einsum("ij,ijk,ijk->k", weights, delta, delta, dtype=np.float64) / v
                            )
                        else:
                            sigma = np.zeros(3)
                        regions.append((*c, *sigma))
            return Item(
                unique(key, ident),
                ident,
                "edge" if symbol else kind,
                geom,
                mass / scale**2,
                raw / scale**2,
                col,
                "" if symbol else label,
                a,
                shape,
                ends,
                path,
                ("glyph",) if symbol else heads,
                direction,
                symbol,
                tuple(regions),
                colour_axes(patch, m) if kind == "image" and regions else (),
                is_text,
                channel in covered,
                min(
                    1.0,
                    (mass / max(mass, intrinsic.get(channel, 0.0), 1e-16))
                    * raw
                    / (scale**2 * max(1.0, geom[2] * geom[3])),
                )
                if kind == "node" and not symbol
                else 0.0,
                original_axis if kind == "node" and not symbol else None,
                intrinsic_size if kind == "node" and not symbol else (),
            )

        letters = label.replace(" ", "")
        if kind == "text" and letters and all(ch in VECTORS for ch in letters):
            # Reading direction in native coordinates. Rotated labels can form a column.
            n = len(letters)
            axis = rotate((1, 0), degrees)
            vertical = abs(axis[1]) > abs(axis[0])
            if axis[int(vertical)] < 0:
                letters = letters[::-1]
            occupied = np.any(paint[:, :, 3] > 0, axis=int(vertical))
            extent = len(occupied)
            gaps = [i for i in range(1, extent) if not occupied[i - 1] and occupied[i]]
            cuts = (
                [0]
                + (gaps if len(gaps) == n - 1 else [round(extent * j / n) for j in range(1, n)])
                + [extent]
            )
            for j, ch in enumerate(letters):
                sl = slice(cuts[j], cuts[j + 1])
                sy, sx = (sl, slice(0, alpha.shape[1])) if vertical else (slice(0, alpha.shape[0]), sl)
                yy, xx = np.nonzero(paint[sy, sx, 3])
                geom = (
                    (x + sx.start) / scale,
                    (y + sy.start) / scale,
                    (sx.stop - sx.start) / scale,
                    (sy.stop - sy.start) / scale,
                )
                if len(xx):
                    geom = (
                        (x + sx.start + float(xx.min())) / scale,
                        (y + sy.start + float(yy.min())) / scale,
                        float(np.ptp(xx) + 1) / scale,
                        float(np.ptp(yy) + 1) / scale,
                    )
                result.append(make(f"{ident}#{j + 1}", sx, geom, rotate(VECTORS[ch], degrees), True, sy))
        else:
            key = ident + "#text" if is_text and len(streams[ident]) > 1 else ident
            result.append(make(key, slice(0, alpha.shape[1]), box, vec, False))

    for cell in meta["cells"]:
        for channel, is_text in streams.get(cell["id"], [(None, False)]):
            collect(cell, channel, is_text)
    return result


WEIGHTS = dict(position=0.30, size=0.25, colour=0.25, detail=0.20)


def quality(f):
    """One additive rule. Position and relative size errors continue past one unit.
    Clip the sum only; a distant copy with identical styling cannot earn a floor."""
    return max(0.0, min(1.0, math.fsum(w * f[k] for k, w in WEIGHTS.items())))


def path_points(a):
    if a.symbol:
        x, y = center(a.box)
        dx, dy = (max(a.box[2:]) * z / 2 for z in a.vec)
        return np.array([[x - dx, y - dy], [x + dx, y + dy]])
    return np.array(a.path if len(a.path) > 1 else [center(a.box)] * 2, dtype=float)


def route(a):
    points = path_points(a)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    z = np.linspace(0, d[-1], 9)
    return np.stack([np.interp(z, d, c) for c in points.T], 1), max(1.0, float(d[-1]))


def style_similarity(a, b, key):
    def value(t):
        raw = t.style.get(key, "0")
        try:
            x = float(raw)
        except (TypeError, ValueError):
            return 0.0
        return x if 0.0 <= x <= 1.0 else 0.0

    return 1.0 - abs(value(a) - value(b))


def fit_edge(a, b, mapping, paths):
    def sample(x):
        if id(x) not in paths:
            paths[id(x)] = route(x)
        return paths[id(x)]

    pa, la = sample(a)
    pb, lb = sample(b)
    ordered = len(a.heads) == len(b.heads) == 1

    def distance(points):
        return float(np.linalg.norm(pa - points, axis=1).mean())

    err = distance(pb)
    ends = b.ends
    # Physical path placement is undirected. The head and ordered endpoints
    # below carry the direction, even if the same ink is traced backwards.
    reverse = distance(pb[::-1])
    if reverse < err:
        err = reverse
        if not ordered:
            ends = ends[::-1]
    pos = 1.0 - 2 * err / max(12.0, (la + lb) / 2)
    size = 1.0 - abs(math.log2(la / lb))
    if ordered:
        direction = 1.0 if not any(a.vec) and not any(b.vec) else angle(a.vec, b.vec)
        # For a U-shaped route a reversal may leave the tangent unchanged.
        # Use the observed chord as well when both endpoints are distinct.
        ca, cb = unit(sub(pa[-1], pa[0])), unit(sub(pb[-1], pb[0]))
        if any(ca) and any(cb):
            direction = min(direction, angle(ca, cb))
    else:
        direction = float(len(a.heads) == len(b.heads))
    detail = [direction]
    if not (a.symbol or b.symbol):
        detail.append(style_similarity(a, b, "dashed"))
        if a.heads and b.heads:
            # Match both markers by physical side. Reversing the XML path and
            # swapping both heads is the same drawing. Swapping only the heads is not.
            def heads(x):
                if len(x.heads) == 1:
                    slot = "startFill" if x.style.get("startArrow", "none") != "none" else "endFill"
                    return ((x.heads[0], x.style.get(slot, "1") != "0"),)
                return tuple(
                    (h, x.style.get(k, "1") != "0") for h, k in zip(x.heads, ("startFill", "endFill"))
                )

            ha, hb = heads(a), heads(b)
            if not ordered and reverse < distance(pb):
                hb = hb[::-1]
            if len(ha) == len(hb) == 2:
                # Each end identifies a direction. Extra metadata on the
                # edge must not dilute a substitution at both endpoints.
                direction = math.fsum(float(h1 == h2) for h1, h2 in zip(ha, hb, strict=True)) / 2
                detail[0] = direction
            else:
                detail.append(float(ha == hb))
        for ref, out in zip(a.ends, ends):
            if ref is not None or out is not None:
                detail.append(endpoint_agreement(ref, out, mapping))
    # Ink per unit length is the stroke size. The same check applies to a glyph
    # and a native arrow, so an enormous stroke cannot impersonate a tiny glyph.
    size -= 0.25 * abs(math.log2(max(a.area, 0.001) / max(b.area, 0.001)) - math.log2(la / lb))
    # A missing head changes the semantic relation, not the location or the paint.
    if len(a.heads) != len(b.heads):
        relation = 0.0
    else:
        # Preserve the measured angular mismatch. Secondary attributes
        # can add error, but cannot restore an incorrect direction.
        relation = max(0.0, direction - math.fsum(1.0 - v for v in detail[1:]) / len(detail))
    return pos, size, relation


def normalized_shape(c):
    if c.shape in ("label", "rectangle", "rect", "text"):
        return "rectangle"
    return c.shape


def orientation(a, b):
    if a.shape == b.shape == "triangle" and len(a.vec) == len(b.vec) == 2 and any(a.vec) and any(b.vec):
        return angle(a.vec, b.vec)

    def deg(t):
        rot = float(t.style.get("rotation") or 0.0)
        if t.kind == "text" or normalized_shape(t) in ("rectangle", "ellipse"):
            return rot
        return rot + {"north": 270, "west": 180, "south": 90}.get(t.style.get("direction"), 0)

    d = math.radians((deg(a) - deg(b)) % 360)
    if a.kind == "text" or a.kind == "image":
        return (1 + math.cos(d)) / 2
    family = normalized_shape(a)
    if family in ("rectangle", "ellipse", "rhombus"):

        def ratio_for(item):
            if item.axis_ratio is not None:
                return item.axis_ratio
            return aspect_axis(*item.box[2:])

        # This is the normalized second moment of the original primitive.
        # The sign carries the long axis. Reflecting or transposing a rotated
        # box must not turn two perpendicular diagonals into an exact match.
        ab = ratio_for(a) * ratio_for(b)
        strength = abs(ab)
        axial_error = (strength - ab * math.cos(2 * d)) / 2
        isotropic_error = 0.0 if family == "ellipse" else (1 - strength) * math.sin(2 * d) ** 2
        return max(0.0, min(1.0, 1.0 - axial_error - isotropic_error))
    return (1 + math.cos(d)) / 2


def factors(a, b, mapping=None, paths=None):
    # Position, apparent dimensions, displayed colour and one content/style term.
    # No rendered reference image comparison. Only native object attributes.
    if a.kind == "edge":
        pos, size, detail = fit_edge(a, b, mapping or {}, paths if paths is not None else {})
    else:
        dx, dy = sub(center(a.box), center(b.box))
        w, h = (max(6.0, (l + r) / 2) for l, r in zip(a.box[2:], b.box[2:]))
        pos = 1.0 - 2 * math.hypot(dx / w, dy / h)

        # Separate scale from fill fraction. A uniform resize changes
        # width/height; density remains constant. An outline and a solid
        # rectangle can have the same bounds but very different densities.
        def relative(u, v):
            return abs(u - v) / min(u, v)

        def coverage(t):
            return min(1.0, max(1.0e-12, t.area / max(1.0, t.box[2] * t.box[3])))

        dims = [relative(max(1.0, a.box[k]), max(1.0, b.box[k])) for k in (2, 3)]
        size_gap = math.hypot(*dims)
        if (
            a.intrinsic_size
            and b.intrinsic_size
            and normalized_shape(a) == normalized_shape(b)
            and normalized_shape(a) in ("rectangle", "ellipse", "rhombus")
        ):
            # Compare projected spans in the two local frames as well as on the page.
            # RMS spans are the square roots of the diagonal second moments, with
            # the common constant for each shape cancelled. A disk stays a disk.
            ra = float(a.style.get("rotation") or 0.0) % 360
            rb = float(b.style.get("rotation") or 0.0) % 360
            if ra or rb:
                rad = math.radians(ra - rb)
                s, c = math.sin(rad), math.cos(rad)

                def local(x, y):
                    w, h = y.intrinsic_size
                    projections = (math.hypot(c * w, s * h), math.hypot(c * h, s * w))
                    return math.hypot(
                        *(
                            relative(max(1.0, u), max(1.0, v))
                            for u, v in zip(x.intrinsic_size, projections, strict=True)
                        )
                    )

                size_gap = max(size_gap, local(a, b), local(b, a))
        da, db = coverage(a), coverage(b)
        # Visible density = intrinsic paint density times exposure. Comparing
        # only the product can make a solid panel with a hidden centre replace
        # a thin frame. When the two factors move together the observed
        # net error already includes both. When they oppose each other,
        # keep both independent squared deviations so they cannot cancel.
        ia, ib = max(da, a.native_density), max(db, b.native_density)
        paint = 0.5 * math.log2(ia / ib)
        exposure = 0.5 * math.log2((da / ia) / (db / ib))
        size = 1.0 - size_gap / math.sqrt(2.0) - 0.5 * max((paint + exposure) ** 2, paint**2 + exposure**2)
        if a.kind == "text":
            detail = (3 * similarity(a.label, b.label) + orientation(a, b)) / 4
        elif normalized_shape(a) != normalized_shape(b):
            detail = 0.0
        else:
            detail = orientation(a, b)
            if normalized_shape(a) == "rectangle":
                # Corner agreement cannot restore a lost axis.
                detail = max(0.0, detail - 0.5 * (1.0 - style_similarity(a, b, "rounded")))
            if a.kind == "node":
                # Same paint signal in absolute units for style. In particular,
                # white-on-white does not turn an outline into a solid panel.
                # A dashed rectangle has visible gaps just like a connector.
                # Use the same half-weight as the rounded boundary term.
                # Both come from resolved SVG, including a zero gap on a
                # hidden or zero-width stroke. The four reward terms stay fixed.
                gap_error = 1.0 - style_similarity(a, b, "dashed")
                detail = max(0.0, detail - abs(da - db) - 0.5 * gap_error)
    ca, cb = (
        a.regions or ((*a.rgb, 0.0, 0.0, 0.0),) * 4,
        b.regions or ((*b.rgb, 0.0, 0.0, 0.0),) * 4,
    )
    distance = (
        math.fsum(math.dist(x, y) for x, y in zip(ca, cb, strict=True)) / 4
        if a.regions or b.regions
        else math.dist(a.rgb, b.rgb)
    )
    if a.texture and b.texture:
        distance = math.hypot(distance, math.dist(a.texture, b.texture))

        # A crop's structural direction is observable even if the colour
        # histogram in every quadrant is the same. Unit smoothing keeps flat
        # crops stable. This is the existing content term, no extra reward.
        def axis(texture):
            dy = math.hypot(*texture[:3])
            dx = math.hypot(*texture[6:9])
            return (dx - dy) / (dx + dy + 1.0)

        detail = max(0.0, detail - abs(axis(a.texture) - axis(b.texture)) / 2)
    colour = math.exp(-distance / 93.0)
    return dict(position=pos, size=size, colour=colour, detail=detail)


# A crop is a single picture in the task schema. It cannot stand in for
# native geometry, even when its colours or placement happen to match.
FAMILIES = ("node", "image", "text", "edge")


def order(a):
    # IDs break ties only for indistinguishable objects.
    return (
        a.box,
        a.kind,
        a.label,
        a.shape,
        tuple(a.rgb),
        a.vec,
        0.0 if a.axis_ratio is None else a.axis_ratio,
        a.intrinsic_size,
        a.path,
        a.heads,
        a.area,
        a.ink,
        a.texture,
        tuple(sorted(a.style.items())),
        a.key,
    )


def ports(seq):
    # An owner with both native geometry and a label is attached via its geometry.
    # Resolve endpoints before assignment: edge quality is then intrinsic to the
    # pair, not a function of which unrelated text or shape won a previous tie.
    out = {}
    for a in sorted(seq, key=lambda x: (FAMILIES.index(x.kind), order(x))):
        out.setdefault(a.owner, a)
    return out


def endpoint_agreement(ref, out, mapping):
    if ref is None or out is None:
        return 0.0
    if not isinstance(mapping, tuple):
        return float(mapping.get(ref) == out)
    a, b = mapping[0].get(ref), mapping[1].get(out)
    if a is None or b is None or a.kind != b.kind:
        return 0.0
    # Compare connected objects in the same coordinate frame, not arbitrary IDs.
    x, y = sub(center(a.box), center(b.box))
    w, h = (max(1.0, (l + r) / 2) for l, r in zip(a.box[2:], b.box[2:]))
    displacement = math.hypot(x / w, y / h, (a.box[2] - b.box[2]) / w, (a.box[3] - b.box[3]) / h)
    return max(0.0, 1.0 - displacement)


def price_basis(gold):
    m = [math.sqrt(t.area) for t in gold]
    return min(m), max(m), math.fsum(m)


def surplus_cost(item, basis):
    """Use the visible ink on both sides. Keep one minimum slot even at zero exposure.

    A hidden duplicate still costs a structural slot. Unexposed pixels do not make
    a nearly correct match hundreds of times more expensive than its target.
    """
    low, _, mass = basis
    return max(low, math.sqrt(item.area)) / mass


def hidden_pairs(gold, pred):
    # Invisible ports can explain only an equivalent invisible port. They are
    # never nearest-neighbour slots for arbitrary extra elements.
    from collections import defaultdict

    def signatures(seq):
        incident = defaultdict(list)
        for x in seq:
            if x.kind == "edge" and x.area > 0:
                for j, owner in enumerate(x.ends):
                    if owner is not None:
                        incident[owner].append((j, len(x.heads)))
        for x in sorted(seq, key=order):
            if x.area == 0:
                yield (
                    (
                        x.kind,
                        x.box,
                        x.ink,
                        x.label,
                        x.shape,
                        # A wholly covered paint can vary in colour without
                        # affecting the scene. Preserve geometry, type,
                        # topology, label, native ink and all other styles.
                        x.covered,
                        tuple(
                            sorted(
                                (k, v)
                                for k, v in x.style.items()
                                if not (
                                    x.covered
                                    and k in {"fillColor", "strokeColor", "fontColor", "gradientColor"}
                                )
                            )
                        ),
                        x.path,
                        x.heads,
                        x.vec,
                        tuple(sorted(incident[x.owner])),
                    ),
                    x,
                )

    if not any(a.area == 0 for a in gold):
        return {}
    slots = defaultdict(list)
    for k, a in signatures(gold):
        slots[k].append(a.key)
    hits = {}
    for k, b in signatures(pred):
        if slots.get(k):
            hits[slots[k].pop()] = b
    return hits


def candidates(u, v, ports_by_side, paths, mass):
    # Keep only pairs whose upper bound is strictly positive. There is no
    # overlap threshold. The bound is derived from the actual position term.
    weights = np.zeros((len(u), len(v)), np.float64)
    boxes = np.asarray([b.box for b in v], dtype=np.float64)
    centers = boxes[:, :2] + 0.5 * boxes[:, 2:]
    for i, a in enumerate(u):
        if a.kind == "edge":
            js = range(len(v))
        else:
            radius = np.maximum(6.0, (boxes[:, 2:] + a.box[2:]) * 0.5)
            delta = np.abs(centers - center(a.box))
            js = np.flatnonzero(np.all(delta * 0.6 <= radius, axis=1))
        weight = math.sqrt(a.area) / mass
        for j in js:
            b = v[j]
            if a.kind == "edge" and (a.symbol or b.symbol) and not (a.arrow and b.arrow):
                continue
            weights[i, j] = weight * quality(factors(a, b, ports_by_side, paths))
    return weights


def match(gold, pred):
    """Maximize the same ratio that score() emits.

    A prediction with structural cost c pays c*(1-q)**2, including c when
    unmatched. For a candidate ratio t, maximize w*q+t*c*q*(2-q) over
    one-to-one pairs. The omitted cost t*(1+sum(c)) is independent of
    matching. A shared t across families makes this a global optimum.
    """
    visible = [a for a in gold if a.area > 0]
    mass = math.fsum(math.sqrt(a.area) for a in visible)
    if not mass:
        raise ValueError("empty visual target")
    hidden = hidden_pairs(gold, pred)
    exempt = {b.key for b in hidden.values()}
    basis = price_basis(visible)
    costs = {b.key: surplus_cost(b, basis) for b in pred if b.key not in exempt}
    endpoint_maps = (ports(gold), ports(pred))
    paths = {}
    blocks = []
    for kind in FAMILIES:
        u = sorted((a for a in visible if a.kind == kind), key=order)
        v = sorted((b for b in pred if b.area > 0 and b.kind == kind), key=order)
        if not u or not v:
            continue
        weights = candidates(u, v, endpoint_maps, paths, mass)
        allowed = weights > 0
        ix, jx = allowed.any(axis=1), allowed.any(axis=0)
        if not ix.any():
            continue
        us = [a for a, t in zip(u, ix) if t]
        vs = [b for b, t in zip(v, jx) if t]
        weights = weights[np.ix_(ix, jx)]
        allowed = weights > 0
        direct = not ((allowed.sum(axis=1) > 1).any() or (allowed.sum(axis=0) > 1).any())
        w = np.array([math.sqrt(a.area) / mass for a in us])[:, None]
        c = np.array([costs[b.key] for b in vs])
        q = np.clip(weights / w, 0.0, 1.0)
        saved = c * q * (2.0 - q)
        blocks.append((us, vs, weights, allowed, saved, direct))
    t = 0.0
    best = hidden
    while True:
        pairs = dict(hidden)
        terms = []
        deductions = []
        for u, v, w, allowed, saved, direct in blocks:
            if direct:
                ii, jj = np.nonzero(allowed)
            else:
                ii, jj = _hungarian_max(w if t == 0 else w + t * saved)
            for i, j in zip(ii, jj):
                if allowed[i, j]:
                    pairs[u[i].key] = v[j]
                    terms.append(float(w[i, j]))
                    deductions.append(float(saved[i, j]))
        den = 1.0 + math.fsum([*costs.values(), *(-x for x in deductions)])
        new = math.fsum(terms) / den
        if new >= t:
            best = pairs
        if new <= t + 1e-14:
            return best, endpoint_maps, paths
        t = new


def score(gold, pred):
    """Target weights never depend on the prediction; missing targets are ordinary zeros."""
    for seq in (gold, pred):
        if len({a.key for a in seq}) != len(seq):
            raise ValueError("duplicate part")
        if any(
            a.area < 0
            or a.ink < 0
            or (a.axis_ratio is not None and not -1.0 <= a.axis_ratio <= 1.0)
            or (
                a.intrinsic_size
                and (
                    len(a.intrinsic_size) != 2
                    or not all(math.isfinite(s) and s >= 0 for s in a.intrinsic_size)
                )
            )
            or not all(map(math.isfinite, (*a.box, *a.rgb, a.area, a.ink, *a.texture, *a.vec)))
            for a in seq
        ):
            raise ValueError("invalid geometry or colour")
    g = [a for a in gold if a.area > 0]
    if not g:
        raise ValueError("empty visual target")
    mass = math.fsum(math.sqrt(a.area) for a in g)
    basis = price_basis(g)
    pairs, mapping, paths = match(gold, pred)
    assigned = {b.key for b in pairs.values()}
    assert len(assigned) == len(pairs)
    rows = []
    for a in g:
        b = pairs.get(a.key)
        f = factors(a, b, mapping, paths) if b else {}
        rows.append(
            dict(
                key=a.key,
                owner=a.owner,
                kind=a.kind,
                box=a.box,
                label=a.label,
                area=a.area,
                ink=a.ink,
                w=math.sqrt(a.area) / mass,
                pred_mass=surplus_cost(b, basis) if b else 0.0,
                pred=b.owner if b else None,
                part=b.key if b else None,
                q=quality(f) if b else 0.0,
                f=f,
                text_paint=bool(b and b.text_paint),
            )
        )
    extra = [b for b in pred if b.key not in assigned]
    base = math.fsum(x["w"] * x["q"] for x in rows)
    # With no counterpart q=0 and the full charge is paid. With a match
    # the unexplained fraction shrinks continuously, down to zero at q=1.
    residual = math.fsum(x["pred_mass"] * (1.0 - x["q"]) ** 2 for x in rows)
    cost = math.fsum(surplus_cost(x, basis) for x in extra)
    anchors = [pairs[a.key].owner for a in gold if not a.area and a.key in pairs]
    n = sum(r["pred"] is not None for r in rows)
    from hashlib import sha256

    target = sha256()
    for a in sorted(gold, key=lambda item: item.key):
        target.update(repr((order(a), a.owner, tuple(a.rgb), a.ends, a.symbol, a.regions)).encode())
    return dict(
        version=VERSION,
        target_digest=target.hexdigest(),
        reward=min(1.0, base / (1.0 + cost + residual)),
        residual=residual,
        base=base,
        extra_cost=cost,
        area=math.fsum(a.area for a in g),
        anchors=anchors,
        matched=n,
        missing=len(g) - n,
        extra=len(extra),
        rows=rows,
        extras=[
            dict(
                owner=b.owner,
                part=b.key,
                box=b.box,
                kind=b.kind,
                label=b.label,
                area=b.area,
                cost=surplus_cost(b, basis),
                text_paint=b.text_paint,
            )
            for b in extra
        ],
    )
