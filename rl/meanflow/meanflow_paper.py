from xml.etree import ElementTree as ET


import math
import re
from PIL import ImageColor


class InvalidGeometry(ValueError):
    """An invalid model-side shape, not a missing render dependency."""


def validate_snapshot(snap):
    # Native bounds can become NaN even for a syntactically valid document.
    # Validate both the source and the derived geometry before saving any data.
    def check(values, size):
        if values is not None and (
            len(values) != size or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
        ):
            raise InvalidGeometry("nonfinite native coordinates")

    check(snap.get("bounds"), 4)
    for cell in snap["cells"]:
        for name in ("bbox", "paint_bbox", "label_bbox"):
            check(cell.get(name), 4)
        for point in cell.get("points") or ():
            check(point, 2)


class InvalidBackground(ValueError):
    """A local input error. Missing assets and renderer failures must still surface."""


def background(raw):
    value = raw.strip().lower()
    if value in ("none", "default", "transparent", ""):
        return None
    if len(value) > 256:
        raise InvalidBackground("overlong background")
    if value.startswith("light-dark("):
        match = re.fullmatch(r"light-dark\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)", value)
        if match is None:
            raise InvalidBackground("malformed light-dark")
        value = match[1].strip()
    try:
        rgba = re.fullmatch(r"rgba\(([^()]*)\)", value)
        if rgba:
            red, green, blue, opacity = (part.strip() for part in rgba[1].split(","))
            alpha = float(opacity[:-1]) / 100.0 if opacity.endswith("%") else float(opacity)
            rgb = ImageColor.getrgb(f"rgb({red},{green},{blue})")
        else:
            channels = ImageColor.getrgb(value)
            rgb = channels[:3]
            alpha = channels[3] / 255.0 if len(channels) == 4 else 1.0
        if not 0 <= alpha <= 1 or any(not 0 <= v <= 255 for v in rgb):
            raise ValueError("colour channel outside range")
    except (ValueError, OverflowError, TypeError) as exc:
        raise InvalidBackground("invalid page colour") from exc
    # The editor renders the page over opaque white paper.
    rgb = tuple(math.floor(255 + (v - 255) * alpha + 0.5) for v in rgb)
    return None if rgb == (255, 255, 255) else "#%02x%02x%02x" % rgb


def paper(xml, view):
    """Transform a supported page colour into an explicit, opaque bottom layer."""
    if "background" not in xml:
        return xml, None
    root = ET.fromstring(xml)
    model = root if root.tag == "mxGraphModel" else root.find("diagram/mxGraphModel")
    if model is None:
        raise InvalidBackground("missing model")
    if "background" not in model.attrib:
        return xml, None
    colour = background(model.attrib.pop("background"))
    if colour is None:
        return ET.tostring(root, encoding="unicode"), None
    cells = model.find("root")
    if cells is None or not len(cells):
        raise InvalidBackground("missing page root")
    used = {n.get("id") for n in root.iter()}
    uid = "meanflow_pdd_page"
    while uid in used:
        uid += "_"
    base = cells[0].get("id")
    layer = next((n for n in cells if n.get("parent") == base), None)
    if layer is None or not base or not layer.get("id"):
        raise InvalidBackground("missing page layer")
    ident = layer.get("id")
    idx = list(cells).index(layer) + 1
    cell = ET.Element(
        "mxCell",
        id=uid,
        parent=ident,
        vertex="1",
        style="shape=rectangle;strokeColor=none;fillColor=" + colour + ";",
    )
    x, y, w, h = view["bounds"]
    ET.SubElement(
        cell,
        "mxGeometry",
        {"as": "geometry", "x": str(x), "y": str(y), "width": str(w), "height": str(h)},
    )
    cells.insert(idx, cell)
    return ET.tostring(root, encoding="unicode"), uid
