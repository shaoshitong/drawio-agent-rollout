"""Rank-zero, CPU-only rendering of pinned native references and explicit crops."""

from html.parser import HTMLParser
import json, math, base64, html, re, io, zipfile
from functools import lru_cache
from dataclasses import replace
from pathlib import Path as P
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from contextlib import contextmanager
from unittest.mock import patch
from PIL import Image
from playwright.sync_api import BrowserType
from meanflow_io import sha, SETTINGS
from meanflow_score_config import path_of, verify_assets
from meanflow_layers import editor, layer_pack, frame
from meanflow_score import items
import meanflow_graph_critic as graph
from drawio.compiler.source import unpack, xml_attributes
import meanflow_pdd_input as guard


@contextmanager
def runtime():
    # Linux LCD subpixel AA differs between transparent and opaque surfaces.
    # Apply the same grayscale AA to every native render and to every paint.
    verify_assets()
    launch = BrowserType.launch

    def monochrome(self, *args, **kw):
        kw["args"] = list(kw.get("args", [])) + ["--disable-lcd-text"]
        return launch(self, *args, **kw)

    with patch.object(BrowserType, "launch", monochrome), editor.Runtime() as browser:
        yield browser


@lru_cache(None)
def read_rows(kind):
    assert kind in ("train", "fixed")
    manifest = (
        path_of(SETTINGS["fixed_file"])
        if kind == "fixed"
        else path_of(SETTINGS["pairs_root"]) / "meanflow_pairs.jsonl"
    )
    b = manifest.read_bytes()
    assert sha(b) == SETTINGS[kind + "_sha256"], "Reference manifest checksum mismatch"
    rows = [json.loads(s) for s in b.splitlines() if s.strip()]
    out = {r["episode_id"]: r for r in rows}
    assert len(out) == len(rows) == (32 if kind == "fixed" else 5344)
    return out


@lru_cache(None)
def local_assets():
    with zipfile.ZipFile(editor.WAR) as f:
        return set(f.namelist())


def inspect_image(v):
    if v.startswith("img/"):
        assert v in local_assets() and ".." not in v.split("/"), ("asset", v[:80])
        return
    fmt, sep, data = v.partition(",")
    assert sep and re.fullmatch(
        r"data:image/(png|jpeg|jpg|bmp|webp|gif|svg\+xml)(?:%3[Bb]base64|;base64)?", fmt, re.I
    ), fmt[:38]
    if "svg+xml" in fmt:
        raw = unquote(data)
        if not raw.lstrip().startswith("<"):
            raw = base64.b64decode(raw).decode("utf8")
        assert not re.search(
            r'<!ENTITY|<\s*(?:script|foreignobject|iframe)\b|(?:java|vb)script:|@import|url\s*\(\s*["\x27]?(?:https?:|//|file:)',
            raw,
            re.I,
        )
        doc = ET.fromstring(raw)
        for elem in doc.iter():
            for k, t in elem.attrib.items():
                key = guard.local(k)
                assert not guard.EVENT.fullmatch(key)
                if key in ("href", "src") and t:
                    if t.startswith("data:image/"):
                        inspect_image(t)
                    else:
                        assert t.startswith("#")
        return
    with Image.open(io.BytesIO(base64.b64decode(data))) as im:
        assert im.format in ("PNG", "JPEG", "BMP", "WEBP", "GIF") and im.width * im.height <= 64000000
        im.verify()


def trusted_xml(b):
    """Only for hash-verified gold, never called on the sampled XML."""
    pg = unpack(b).pages[0]

    def emit(n):
        if isinstance(n, str):
            return html.escape(n, quote=False)
        attrs = dict(n.attrs)
        if attrs.get("link"):
            attrs.pop("link")  # non-painting external click target
        for k, v in list(attrs.items()):
            if k in ("value", "label") and "<" in v:
                # A hyperlink in an archived text label must not navigate the editor.
                v = re.sub(r'(<a\b[^>]*?)\s+href=(?:"[^"]*"|\x27[^\x27]*\x27)', r"\1", v, flags=re.I)
                v = re.sub(r'\sdata-font-src=(?:"[^"]*"|\x27[^\x27]*\x27)', "", v, flags=re.I)
                attrs[k] = re.sub(r"<meta\s+charset=[^>]*>", "", v, flags=re.I)
        s = "<" + n.tag + xml_attributes(attrs.items())
        if not n.children:
            return s + "/>"
        return s + ">" + "".join(emit(c) for c in n.children) + "</" + n.tag + ">"

    return emit(pg.model)


def validate_gold(xml):
    assert not guard.DECL.search(xml)
    root = ET.fromstring(xml)
    assert root.tag == "mxGraphModel"
    for el in root.iter():
        attrs = dict(el.attrib)
        if "style" in attrs:
            styles = attrs["style"].split(";")
            for i, v in enumerate(styles):
                if v.startswith("image="):
                    inspect_image(v[6:])
                    styles[i] = ""
            attrs["style"] = ";".join(styles)
        for k in ("value", "label"):
            if k not in attrs:
                continue
            v = attrs.pop(k)
            if "<" not in v:
                continue
            # Keep literal text such as &lt;video&gt; as text. The XML parser already
            # removed its own escape layer and the HTML parser handles the next one.
            if not re.search(r"(?:^|;)html=1(?:;|$)", attrs.get("style", "")) and re.fullmatch(r"<\w+>", v):
                continue

            class Labels(HTMLParser):
                def handle_starttag(self, tag, aa):
                    assert tag not in ("script", "iframe", "embed", "object", "foreignobject", "style"), tag
                    for key, t in aa:
                        assert not guard.EVENT.fullmatch(guard.local(key))
                        if not t:
                            continue
                        if guard.local(key) in guard.LINK:
                            if t.startswith("data:image/"):
                                inspect_image(t)
                            else:
                                assert t.startswith("#"), ("external reference", t[:12])
                        elif guard.local(key) == "style":
                            assert not re.search(
                                r'@import|(?:java|vb)script:|url\s*\(\s*["\x27]?(?:https?:|//|file:)', t, re.I
                            )

                def handle_decl(self, decl):
                    raise ValueError("unexpected declaration")

            l = Labels()
            l.feed(v)
            l.close()
        guard.markup(el.tag, list(attrs.items()), False)


from meanflow_paper import paper


def reference(kind, episode, browser=None):
    row = read_rows(kind)[episode]
    w, h = map(int, row["canvas"])
    assert [w, h] == row["canvas"] and P(episode).name == episode and episode not in ("", ".", "..")
    if kind == "train":
        f = path_of(SETTINGS["pairs_root"]) / episode / "meanflow.xml"
        path = f.with_name("image.png")
        assert f.resolve() == f and path.resolve() == path
        b = f.read_bytes()
        assert sha(b) == row["gold_sha"] and sha(path.read_bytes()) == row["sha256"]
        gt, cv = graph.compile_gold_bytes(b, (w, h))
        assert gt is not None and cv == (w, h)
        s, dx, dy = gt._align
    else:
        ref = graph.compile_ir_jsonl(row["ir_text"], emit_xml=True, emit_jsonl=False)
        assert ref.report["checks"] and all(ref.report["checks"].values())
        b = ref.xml
        path = path_of(SETTINGS["fixed_images"]) / (episode + ".png")
        s, dx, dy = 1.0, 0.0, 0.0
    assert path.resolve() == path and path.is_file()
    with Image.open(path) as im:
        assert im.size == (w, h)
    assert 0 < s <= 1.0 and all(math.isfinite(u) for u in (s, dx, dy))
    # Native renderer floors translation in pixel units. Snap to the closest pixel.
    tx, ty = math.floor(dx + 0.5), math.floor(dy + 0.5)
    view = frame((w - 1e-5) / s, (h - 1e-5) / s, s, -(tx + 1e-6) / s, -(ty + 1e-6) / s)
    assert view["dimensions"] == [w, h]
    view.update(target=True, source=sha(b), alignment=[s, dx, dy])
    xml = trusted_xml(b)
    if kind == "train" and browser is not None:
        validate_gold(xml)
        bounds = native_box(browser, xml)
        mode, align = select((w, h), declared(xml), bounds, view["alignment"])
        view = projection((w, h), align, view["source"])
        view.update(reference_mode=mode)
    xml, _ = paper(xml, view)
    return xml, view, path


def target(browser, kind, episode):
    xml, view, path = reference(kind, episode, browser)
    pack = layer_pack(browser, xml, view)
    meta = pack[0]
    data = items(pack)
    s, dx, dy = view["alignment"]
    tx, ty = meta["transform"]["offset"]
    assert abs(dx - tx) <= 0.501 and abs(dy - ty) <= 0.501
    if s != 1.0:

        def project(item):
            style = dict(item.style)
            for k, d in (("fontSize", 12), ("strokeWidth", 1)):
                style[k] = str(s * float(style.get(k, d)))
            return replace(
                item,
                intrinsic_size=tuple(x * s for x in item.intrinsic_size),
                area=item.area * s * s,
                ink=item.ink * s * s,
                box=tuple(s * x for x in item.box),
                path=tuple((s * x, s * y) for x, y in item.path),
                style=style,
            )

        data = [project(a) for a in data]
    assert len(data) > 0 and sum(x.area for x in data) > 0, ("empty gold", episode)
    return data, path, view, meta["mae"]


def native_box(browser, xml):
    snap = browser.call("snapshot", xml)
    bounds = snap.get("bounds")
    if not bounds or len(bounds) != 4:
        return None
    x, y, w, h = map(float, bounds)
    if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
        return None
    return [x, y, w, h]


def declared(xml):
    root = ET.fromstring(xml)
    model = root if root.tag == "mxGraphModel" else root.find("diagram/mxGraphModel")
    if model is None:
        return None
    try:
        s = float(model.get("pageScale", "1"))
        w = float(model.get("pageWidth", "0")) * s
        h = float(model.get("pageHeight", "0")) * s
        if not all(math.isfinite(x) and x > 0 for x in (s, w, h)):
            return None
    except ValueError:
        return None
    return [w, h, int(model.get("page") != "0")]


def projection(canvas, align, source=None):
    w, h = canvas
    s, dx, dy = align
    if not 0 < s <= 1 or not all(math.isfinite(j) for j in (dx, dy, s)):
        raise ValueError("Invalid reference frame")
    tx, ty = math.floor(dx + 0.5), math.floor(dy + 0.5)
    return dict(
        bounds=[-(tx + 1.0e-6) / s, -(ty + 1.0e-6) / s, (w - 1.0e-5) / s, (h - 1.0e-5) / s],
        dimensions=[int(w), int(h)],
        scale=s,
        target=True,
        source=source,
        alignment=[s, dx, dy],
    )


def select(canvas, page, box, old):
    w, h = canvas
    if not box:
        return "graph", old
    x, y, bw, bh = box
    if (
        page
        and page[2]
        and abs(page[0] - w) < 0.5
        and abs(page[1] - h) < 0.5
        and x < w
        and y < h
        and x + bw > 0
        and y + bh > 0
    ):
        return "page", [1.0, 0, 0]
    # Native exports have an integer pixel origin and a symmetric canvas
    # margin. They may have been downsampled to a 2400 px content frame.
    scale = min(1.0, 2400.0 / max(bw, bh))
    if scale < 1 and abs(max(w, h) - 2416) > 1:
        scale = 1.0
    left, top = math.floor(x * scale), math.floor(y * scale)
    ew, eh = math.ceil((x + bw) * scale) - left, math.ceil((y + bh) * scale) - top
    mx, my = w - ew, h - eh
    if min(mx, my) >= -1 and abs(mx - my) <= 2:
        pad = max(0, math.floor((mx + my) / 4 + 0.5))
        return ("export" if scale == 1 else "resized"), [scale, pad - left, pad - top]
    return "graph", old
