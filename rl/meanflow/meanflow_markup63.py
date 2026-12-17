"""Direct, uncompressed editable markup benchmark. Preserve raw model text."""

import re, html, hashlib
from xml.etree import ElementTree as ET

from drawio.compiler import meanflow_crop as crop

SYSTEM = 'Reconstruct the page in ONE uncompressed XML response. For each embedded picture, photo, logo, screenshot, or raster results panel, use ONE image cell. Copy that exact local region from the original input, rather than reasoning through, transcribing or drawing its internal details. Example only:\n<mxCell id="p" vertex="1" parent="1" style="shape=image;image=crop(120,80,300,200);"><mxGeometry x="120" y="80" width="300" height="200" as="geometry"/></mxCell>\nUse the cell format shown, with parent="1", no label and no extra style. Replace the ID and numbers. Both rectangles use absolute canvas pixels even if the picture is inside a group. crop(x,y,width,height) selects source pixels from the top left of the original canvas. mxGeometry specifies placement on that same canvas. For faithful reconstruction use the same rectangle twice. All coordinates must be in bounds. Use a tight rectangle per picture. Never paste the full page, tiles, duplicate crops, links, paths or image data. Keep text, editable tables, arrows, connectors, boxes and other editable objects as native components, including annotations over pictures. Draw background panels first, then pictures, then their editable overlays. Never use a crop in place of editable objects. Omit crop cells when there are no embedded pictures.'
SYSTEM_SHA = hashlib.sha256(SYSTEM.encode()).hexdigest()


def messages(text):
    # Identical for every canvas and prompt. No gold metadata enters sampling.
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image"}]},
    ]


def prompt(canvas):
    w, h = map(int, canvas)
    assert w > 0 and h > 0
    return (
        """Describe the source image as an editable Draw.io graph. Return one uncompressed XML document only. Use the following native format. These values are examples only.
<mxfile><diagram name="Page-1"><mxGraphModel pageWidth="800" pageHeight="600"><root>
<mxCell id="0"/><mxCell id="1" parent="0"/>
<mxCell id="a" value="Input" style="rounded=1;fillColor=#dae8fc" vertex="1" parent="1"><mxGeometry x="20" y="20" width="110" height="45" as="geometry"/></mxCell>
<mxCell id="b" value="Output" vertex="1" parent="1"><mxGeometry x="170" y="20" width="100" height="45" as="geometry"/></mxCell>
<mxCell id="e1" edge="1" parent="1" source="a" target="b" style="endArrow=block"><mxGeometry relative="1" as="geometry"/></mxCell>
</root></mxGraphModel></diagram></mxfile>
Set pageWidth and pageHeight to the actual canvas size. Keep object IDs unique, short, and distinct from the root 0 and layer 1. Use parent-local pixel coordinates, editable text in value and native styles. Free edge ends and waypoints may use mxPoint. Draw containers before their children and preserve visual stacking. Map boxes, labels, hierarchy and arrows first. Simplify repetitions and keep style strings short. Escape XML attributes. Use no Markdown, external resources or compressed data. Close all tags. Produce the actual graph now. """
        + f"The input canvas is exactly {w} by {h} pixels."
    )


def native(text, canvas=None):
    # Never repair tags or infer missing objects, canvas size, parents, or edges.
    from meanflow_graph_critic import compile_bytes, CanonicalGraph
    from meanflow_adapter import valid_numbers, invalid_encoding

    if invalid_encoding(text):
        return None, None, "declaration"
    from drawio.compiler.source import CompileError

    if not text.strip():
        return None, None, "empty"
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.I):
        return None, None, "declaration"
    try:
        body = text.strip().encode("utf-8")
        node = ET.fromstring(body)
        if node.tag == "mxfile":
            if len(node.findall("diagram")) != 1 or node.find("diagram/mxGraphModel") is None:
                return None, None, "page"
        elif node.tag != "mxGraphModel":
            return None, None, "format"
        from meanflow_paper import background, InvalidBackground

        model = node if node.tag == "mxGraphModel" else node.find("diagram/mxGraphModel")
        try:
            background(model.get("background", ""))
        except InvalidBackground:
            return None, None, "invalid_background"
        requests = crop.inspect_document(node, canvas)
        if not requests:
            from meanflow_pdd_input import native_only, UnsupportedResource

            try:
                native_only(text)
            except UnsupportedResource:
                return None, None, "invalid_paint"
        if requests:
            from meanflow_pdd_input import markup as check_nonimage, UnsupportedResource

            try:
                for el in node.iter():
                    if el not in requests:
                        check_nonimage(el.tag, el.attrib.items(), False)
            except UnsupportedResource:
                return None, None, "asset"
        # External references and active content are never passed to a renderer.
        for elem in node.iter():
            if elem.tag.lower().rsplit("}", 1)[-1] in {
                "script",
                "iframe",
                "objectembed",
                "embed",
                "foreignobject",
                "image",
            }:
                return None, None, "active"
            for k, v in elem.attrib.items():
                if elem in requests and k == "style":
                    continue
                if k.lower() in ("link", "href", "src", "xlink:href") and v.strip():
                    return None, None, "asset"
                if re.search(
                    r"(?:<\s*(?:script|img|iframe|embed|object|svg)\b|(?:^|;)\s*image\s*=|on(?:load|click|error|mouseover)\s*=|javascript\s*:|url\(\s*https?://)",
                    html.unescape(v),
                    re.I,
                ):
                    return None, None, "asset"
        comp = compile_bytes(body)
        if not comp.report.get("checks") or not all(comp.report["checks"].values()):
            return None, None, "checks"
        if len(comp.document.pages) != 1:
            return None, None, "no_page"
        g = CanonicalGraph(comp.document.pages[0])
        if not g.nodes:
            return None, None, "no_vertices"
        g.crop_requests = crop.bind(comp, g, requests)
        if not valid_numbers(text):
            return None, None, "invalid_geometry"
        return comp, g, "pass"
    except crop.CropError as exc:
        return None, None, exc.code
    except (ET.ParseError, CompileError, UnicodeEncodeError) as exc:
        return None, None, type(exc).__name__


_FIELDS = ("r_compile", "r_recall", "r_box", "r_style", "r_label")


def judge(prompt, completions, stop_reason, episode_id, gold_ir_text, canvas, **kwargs):
    # The compatibility entry uses the same scoring code. No XML is re-tokenized.
    from meanflow_judge_v76 import judge as snapshot_judge

    if not all(k in kwargs for k in ("completion_ids", "tokenizer", "end_think_id")):
        kwargs.update(_score_only=True, completion_ids=None, tokenizer=None, end_think_id=None)
    return snapshot_judge(
        prompt=prompt,
        completions=completions,
        stop_reason=stop_reason,
        episode_id=episode_id,
        gold_ir_text=gold_ir_text,
        canvas=canvas,
        **kwargs,
    )


def canon(cell):
    def tree(tag, top=False):
        a = tuple(sorted((k, v) for k, v in tag.attrib.items() if not (top and k == "id")))
        return (tag.tag, a, (tag.text or "").strip(), tuple(tree(e) for e in tag))

    return tree(cell, True)


def guard(text, canvas):
    from meanflow_limits_v17 import overlong_loop

    # Split at cell boundaries, not at newlines. Minified markup is legitimate.
    if text.count("</mxfile>") >= 2:
        a = text.strip().split("</mxfile>")
        if a[0].strip() == a[1].strip() and a[0].strip():
            return True, "xml_document_repeat"
    items = text.rsplit("<mxCell", 41)
    tail = items[-1]
    if len(tail) > 2048 and overlong_loop(tail[-32768:]):
        return True, "xml_overlong_line"
    if len(items) < 7:
        return False, ""
    w, h = canvas
    keys = []
    drift = 0
    for seg in items[-min(len(items) - 1, 20) :]:
        end = seg.find("</mxCell>")
        if end >= 0:
            body = "<mxCell" + seg[: end + 9]
        elif "/>" in seg and seg.index("/>") + 1 == seg.index(">"):
            body = "<mxCell" + seg[: seg.index("/>") + 2]
        else:
            continue
        if "<!" in body:
            continue
        try:
            cell = ET.fromstring(body)
        except (ValueError, ET.ParseError):
            continue
        keys.append(canon(cell))
        geo = cell.find("mxGeometry")
        bad = False
        if geo is not None:
            for pt in [geo, *geo.iter("mxPoint")]:
                if pt.attrib.get("relative") == "1":
                    continue
                try:
                    x, y = (float(pt.get(k, "0")) for k in ("x", "y"))
                except ValueError:
                    continue
                bad = bad or x < -0.5 * w or x > 1.8 * w or y < -0.5 * h or y > 1.8 * h
        drift = drift + 1 if bad else 0
        if drift >= 6:
            return True, "xml_coord_drift_oob"
        recent = keys[-12:]
        if len(recent) == 12 and any(
            all(recent[i] == recent[i - p] for i in range(p, 12)) for p in range(1, 5)
        ):
            return True, "xml_repeat_sig_streak"
    return False, ""
