"""Measure only the editable payload of the same page used by the V1 judge."""

import hashlib, html, re
from drawio.compiler.source import unpack, xml_attributes

# References are measurement views. The compiler always scores the original XML.
# An asset or inline stencil is one opaque value, never its base64/deflate payload.
BLOB = re.compile(r"[A-Za-z0-9+/_%-]{128,}={0,2}")
DATA = re.compile(r'data:[^;,\s"<>]{1,96}(?:;base64)?,[^;"<>\s]*', re.I)
STENCIL = re.compile(r"\bstencil\([^)]*\)", re.I)


def value_text(value):
    if len(value) >= 128:
        value = BLOB.sub("asset", value)
    if "data:" in value.lower():
        value = DATA.sub("asset", value)
    return value


# Some clipboard exports contain the whole graph URL-encoded in an invisible
# HTML span. It is document metadata, never a label to be generated.
HIDDEN = re.compile(r"%3c(?:mxGraphModel|mxfile|root)[^<>\s]*", re.I)
TAG = re.compile(
    r"<(?:/?(?:div|span|p|a|font|b|u|i|ul|li|ol|img|br|sup|sub|strong|em|table|td|tr|tbody|h[1-6])\b)[^>]*>",
    re.I,
)


def label(v):
    v = html.unescape(v)
    v = TAG.sub(" ", v)
    if "%3c" in v.lower():
        v = HIDDEN.sub(" ", v)
    return value_text(" ".join(v.split()))


def text_for_count(xml, canvas):
    source = unpack(xml)
    page = source.pages[0]
    roots = page.model.elements("root")
    assert len(roots) == 1
    root = roots[0]
    names = {}

    def emit(node):
        if isinstance(node, str):
            return html.escape(value_text(node.strip()), quote=False)
        pairs = []
        for k, v in node.attrs.items():
            if (
                k in ("source_svg_object", "matplotlib_artist_gid", "extFonts", "link", "href", "src")
                or v == ""
            ):
                continue
            if k in ("id", "parent", "source", "target"):
                v = names.setdefault(v, str(len(names)))
            elif k in ("label", "value") and (
                "html=1" in node.get("style", "") or "<span" in v or "<div" in v
            ):
                v = label(v)
            elif k == "style":
                parts = []
                for item in STENCIL.sub("stencil", value_text(v)).split(";"):
                    if not item or item.partition("=")[0].lower() in ("image", "extfonts", "fontsource"):
                        continue
                    parts.append(item)
                v = ";".join(parts)
            else:
                v = value_text(v)
            if v:
                pairs.append((k, v))
        start = "<" + node.tag + xml_attributes(pairs)
        inner = "".join(emit(c) for c in node.children)
        return start + ">" + inner + "</" + node.tag + ">" if inner else start + "/>"

    width, height = map(int, canvas)
    out = (
        f'<mxfile><diagram name="Page-1"><mxGraphModel pageWidth="{width}" pageHeight="{height}">'
        + emit(root)
        + "</mxGraphModel></diagram></mxfile>"
    )
    return out, page.encoding, len(root.elements())


def measure(tokenizer, data, row):
    assert hashlib.sha256(data).hexdigest() == row["gold_sha"]
    text, encoding, n = text_for_count(data, row["canvas"])
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert ids and n > 0
    return len(ids), n, encoding, len(text), len(data)
