"""One-shot explicit, in-canvas screenshot crops. Never resolve a resource supplied by an answer."""

from __future__ import annotations
import base64
from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
import re
import os
import tempfile
from xml.etree import ElementTree as ET

MAX_CROPS = 128
MAX_TOTAL_AREA = 2
MAX_UNION_PERCENT = 98
MAX_SINGLE_PERCENT = 97.5
MAX_PIXELS = 32_000_000
MAX_EDGE = 16_384
NUMBER = r"[0-9]{1,6}(?:\.[0-9]{1,6})?"
SPEC = re.compile(r"crop\(\s*(" + NUMBER + (r")\s*,\s*(" + NUMBER) * 3 + r")\s*\)")
KEY = re.compile(r"(?:^|;)\s*image\s*=", re.I)
SHAPE = re.compile(r"(?:^|;)\s*shape\s*=\s*image\s*(?:;|$)", re.I)
DECL = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.I)


class CropError(ValueError):
    def __init__(self, code):
        self.code = "crop_" + code
        super().__init__(self.code)


@dataclass(frozen=True)
class Request:
    ident: str
    source: tuple[int, int, int, int]
    dest: tuple[float, float, float, float]


def frame_size(canvas):
    if not isinstance(canvas, (tuple, list)) or len(canvas) != 2:
        raise CropError("canvas")
    w, h = canvas
    if (
        not all(isinstance(v, (float, int)) and 0 < v <= MAX_EDGE and v == int(v) for v in (w, h))
        or w * h > MAX_PIXELS
    ):
        raise CropError("canvas")
    return int(w), int(h)


def checked_box(values, frame):
    x, y, w, h = values
    if not (0 <= x and 0 <= y and w >= 1 and h >= 1 and x + w <= frame[0] and y + h <= frame[1]):
        raise CropError("bounds")
    return (x, y, w, h)


def snap(box, frame):
    """Nearest pixel edges, half up. Reference rectangles are clipped and deduplicated."""
    x, y, w, h = box
    left, top = max(0, x), max(0, y)
    right, bottom = min(frame[0], x + w), min(frame[1], y + h)
    if not (right > left and bottom > top):
        return None
    x0 = min(frame[0] - 1, math.floor(left + 0.5))
    y0 = min(frame[1] - 1, math.floor(top + 0.5))
    return (x0, y0, max(1, math.floor(right + 0.5) - x0), max(1, math.floor(bottom + 0.5) - y0))


def reference_boxes(boxes, canvas):
    dims = frame_size(canvas)
    return tuple(dict.fromkeys(q for b in boxes if (q := snap(b, dims)) is not None))


def union_area(boxes):
    bounds = sorted({v for x, _, w, _ in boxes for v in (x, x + w)})
    total = 0.0
    for a, b in zip(bounds, bounds[1:]):
        high = -math.inf
        for y, end in sorted((y, y + h) for x, y, w, h in boxes if x < b and x + w > a):
            total += (b - a) * max(0.0, end - max(y, high))
            high = max(high, end)
    return total


def limits(boxes, frame):
    canvas = frame[0] * frame[1]
    if len(boxes) > MAX_CROPS:
        raise CropError("count")
    if sum(w * h for _, _, w, h in boxes) > MAX_TOTAL_AREA * canvas:
        raise CropError("budget")
    if (
        any(100 * w * h >= MAX_SINGLE_PERCENT * canvas for x, y, w, h in boxes)
        or 100 * union_area(boxes) >= MAX_UNION_PERCENT * canvas
    ):
        raise CropError("page")


def parse_cell(c, frame):
    if (
        c.tag != "mxCell"
        or c.get("vertex") != "1"
        or c.get("parent") != "1"
        or not c.get("id")
        or c.get("value", "")
        or set(c.attrib) - {"style", "id", "vertex", "parent", "value"}
        or len(c) != 1
        or c[0].tag != "mxGeometry"
        or (c.text or "").strip()
    ):
        raise CropError("cell")
    geo = c[0]
    fields = ("x", "y", "width", "height")
    if (
        geo.get("as") != "geometry"
        or set(geo.attrib) != {*fields, "as"}
        or len(geo)
        or (geo.text or "").strip()
    ):
        raise CropError("geometry")
    if not all(re.fullmatch(NUMBER, geo.get(key)) for key in fields):
        raise CropError("number")
    dst = checked_box(tuple(float(geo.get(k)) for k in fields), frame)
    style = {}
    for part in c.get("style", "").split(";"):
        if not part.strip():
            continue
        k, eq, v = part.partition("=")
        if not eq and k == "image" and not style:
            k, eq, v = "shape", "=", "image"
        if not eq or k in style:
            raise CropError("style")
        style[k] = v
    if style.pop("shape", None) != "image":
        raise CropError("style")
    m = SPEC.fullmatch(style.pop("image", ""))
    safe = {
        "aspect": {"variable", "fixed"},
        "imageAspect": {"0", "1"},
        "rounded": {"0"},
        "imageBorder": {"none"},
        "whiteSpace": {"wrap"},
        "html": {"0", "1"},
        "strokeColor": {"none"},
        "fillColor": {"none"},
        "verticalLabelPosition": {"bottom"},
        "verticalAlign": {"top", "middle"},
    }
    if not m or not all(k in safe and v in safe[k] for k, v in style.items()):
        raise CropError("style")
    source = checked_box(tuple(map(float, m.groups())), frame)
    return Request(c.get("id"), snap(source, frame), dst)


def inspect_document(node, canvas):
    """Recognize only real top-level mxCell instructions. No URLs or arbitrary image values."""
    import html

    candidates = []
    for c in node.iter():
        style = html.unescape(c.get("style", ""))
        if KEY.search(style) or SHAPE.search(style):
            candidates.append(c)
    if not candidates:
        return {}
    if len(candidates) > MAX_CROPS:
        raise CropError("count")
    if node.tag == "mxfile" and len(node) == 1 and node[0].tag == "diagram" and len(node[0]) == 1:
        model = node[0][0]
    else:
        model = node
    if model.tag != "mxGraphModel" or len(model) != 1 or model[0].tag != "root":
        raise CropError("format")
    sizes = [model.get(k, "") for k in ("pageWidth", "pageHeight")]
    if not all(re.fullmatch(NUMBER, z) for z in sizes):
        raise CropError("canvas")
    dims = frame_size(tuple(map(float, sizes)))
    if canvas is not None and frame_size(canvas) != dims:
        raise CropError("canvas")
    root = model[0]
    ids = [c.get("id") for c in root if c.get("id") is not None]
    if (
        len(root) < 3
        or len(ids) != len(set(ids))
        or root[0].tag != "mxCell"
        or root[0].attrib != {"id": "0"}
        or root[1].tag != "mxCell"
        or root[1].attrib != {"id": "1", "parent": "0"}
    ):
        raise CropError("layer")
    direct = set(root[2:])
    if any(c not in direct for c in candidates):
        raise CropError("cell")
    req = {c: parse_cell(c, dims) for c in candidates}
    if len({v.ident for v in req.values()}) != len(req):
        raise CropError("ids")
    crop_ids = {v.ident for v in req.values()}
    if any(c.get("parent") in crop_ids for c in node.iter()):
        raise CropError("parent")
    limits([v.source for v in req.values()], dims)
    limits([v.dest for v in req.values()], dims)
    return req


def bind(co, pg, req):
    """Resolve ID changes made by the official compiler, keeping original source byte spans."""
    actual = {c.uid: c for c in pg.nodes if any(str(k).strip().lower() == "image" for k in pg.style[c.uid])}
    if len(actual) != len(req):
        raise CropError("mapping")
    if not req:
        return {}
    if len(pg.nodes) == len(req):
        raise CropError("only")
    by_original = {r.ident: r for r in req.values()}
    names = {str(d["id"]): str(d["original_id"]) for d in co.source_map["pages"][0]["cells"]}
    mapping = {}
    for uid, c in actual.items():
        origin = names.get(str(c.name))
        if origin not in by_original:
            raise CropError("mapping")
        value = by_original.pop(origin)
        if not all(abs(a - b) < 1e-7 for a, b in zip(value.dest, pg.box(c), strict=True)):
            raise CropError("mapping")
        mapping[uid] = value
    if by_original:
        raise CropError("mapping")
    return mapping


def read_source(image, canvas):
    """The caller binds a trusted input. XML has no mechanism for choosing a file."""
    from PIL import Image

    dims = frame_size(canvas)
    with Image.open(image) as im:
        if im.format != "PNG" or im.size != dims or getattr(im, "is_animated", False):
            raise ValueError("Unexpected source PNG dimensions or encoding")
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            surface = Image.new("RGB", dims, "white")
            surface.paste(rgba, mask=rgba.getchannel("A"))
            return surface
        return im.convert("RGB")


def rect(box):
    x, y, w, h = box
    return x, y, x + w, y + h


def materialize(text, image, canvas):
    """Export valid symbolic XML with local PNG payloads. Never modifies sampled text or IDs."""
    from meanflow_markup63 import native
    from meanflow_pdd_input import native_only
    from .compiler import compile_bytes

    co, pg, why = native(text, canvas)
    if pg is None:
        raise ValueError(why)
    node = ET.fromstring(text.strip())
    requests = inspect_document(node, canvas)
    if not requests:
        native_only(text)
        return text.strip().encode("utf8")
    bound = bind(co, pg, requests)
    if bound != pg.crop_requests:
        raise CropError("mapping")
    # Enforce the old renderer boundary on the rest of the document before
    # a trusted PNG is inserted. None of the model's image strings are copied.
    for cell in requests:
        cell.set("style", "rounded=0")
    native_only(ET.tostring(node, encoding="unicode"))
    surface = read_source(image, canvas)
    # Keep XML order: a background may precede an image and editable labels may follow it.
    for cell, r in requests.items():
        b = BytesIO()
        surface.crop(rect(r.source)).save(b, format="PNG", compress_level=3)
        payload = base64.b64encode(b.getvalue()).decode("ascii")
        cell.set(
            "style",
            "shape=image;imageAspect=0;aspect=variable;image=data:image/png%3Bbase64," + payload + ";",
        )
    data = ET.tostring(node, encoding="utf-8")
    compiled = compile_bytes(data)
    if not compiled.report["checks"] or not all(compiled.report["checks"].values()):
        raise CropError("output")
    return data


def export(text, image, canvas, dest):
    """Idempotent atomic publication, without replacing an older diagram."""
    dest = Path(dest)
    if dest.is_symlink() or (
        isinstance(image, (str, os.PathLike)) and dest.resolve() == Path(image).resolve()
    ):
        raise ValueError("Choose a fresh output name")
    data = materialize(text, image, canvas)
    if dest.exists():
        if dest.read_bytes() != data:
            raise FileExistsError(dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb", dir=dest.parent, suffix=".tmp", prefix="meanflow_crop_", delete=False
    ) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    os.replace(f.name, dest)
    return dest


def main():
    import argparse
    from PIL import Image

    p = argparse.ArgumentParser(description="Compile crop(x,y,width,height) against the original PNG.")
    p.add_argument("markup", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.markup.resolve() == args.output.resolve():
        raise ValueError("Keep sampled XML separate")
    with Image.open(args.source) as im:
        dims = im.size
    export(args.markup.read_text(encoding="utf-8"), args.source, dims, args.output)
    print("Crop export complete")


if __name__ == "__main__":
    main()
