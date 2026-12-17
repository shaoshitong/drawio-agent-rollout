"""MeanFlow V3.1 actor adapter. Compile the sampled XML once and send the very same tensor to the loss."""

import bisect, math, codecs
from collections import defaultdict
import numpy as np
from meanflow_io import verified

verified()
import meanflow_markup63 as fmt
from drawio.compiler import meanflow_crop as crop
from meanflow_score import items, score, VERSION


def compile_target(runtime, xml, geometry):
    from meanflow_layers import layer_pack
    from meanflow_paper import paper

    return items(layer_pack(runtime, paper(xml, geometry)[0], geometry))


def render_origins(payload, co):
    """Keep authored names. Bind each unnamed XML child to its own source interval."""
    cells = co["pages"][0]["cells"] if isinstance(co, dict) else co.source_map["pages"][0]["cells"]
    missing = [x for x in cells if not x["original_id"]]
    if not missing:
        return payload, {}
    import xml.etree.ElementTree as ET

    root = ET.fromstring(payload)
    model = root if root.tag == "mxGraphModel" else root.find("diagram/mxGraphModel")
    if model is None or model.find("root") is None:
        raise ValueError("missing model root")
    children = list(model.find("root"))
    reserved = {
        v for el in root.iter() for k, v in el.attrib.items() if k in {"id", "source", "target", "parent"}
    }
    aliases = {}
    for cell in missing:
        ix = cell["root_child_index"]
        if not 1 <= ix <= len(children) or ix in aliases:
            raise ValueError(("invalid source index", ix))
        el = children[ix - 1]
        if el.tag != cell["element"] or el.get("id"):
            raise ValueError(("unexpected render source", ix))
        if el.tag != "mxCell" and el.find("mxCell") is None:
            raise ValueError(("not a cell", ix))
        uid = "meanflow_pdd_source_" + str(ix)
        while uid in reserved:
            uid += "_"
        reserved.add(uid)
        aliases[ix] = uid
        el.set("id", uid)
    return ET.tostring(root, encoding="unicode"), aliases


def xml_cell_ranges(raw, cells):
    """Return exact half-open UTF-8 byte intervals on the native stripped view.

    A comment, processing instruction, CDATA section, or literal text in the
    gap after an element cannot extend its span. A direct user object includes
    its entire wrapper, regardless of the number of nested child elements.
    """
    from xml.parsers import expat
    import re

    if not isinstance(raw, bytes) or not raw:
        raise ValueError("expected original native UTF-8 XML bytes")
    # Only the two native, single-page, uncompressed paths accepted by the
    # compiler. An unrelated <root> inside a user object is never a cell table.
    paths = (["mxGraphModel", "root"], ["mxfile", "diagram", "mxGraphModel", "root"])
    parser = expat.ParserCreate()
    stack = []
    spans = []
    pending = None
    # A literal ">" or "/>" inside an attribute is not the end of a start tag.
    opening = re.compile(rb"""<[^<>"']*(?:(?:"[^"]*"|'[^']*')[^<>"']*)*>""")

    def start(tag, attrs):
        nonlocal pending
        if stack in paths:
            begin = parser.CurrentByteIndex
            ordinal = len(spans)
            if pending is not None or ordinal >= len(cells):
                raise ValueError("unexpected direct root element")
            cell = cells[ordinal]
            loc = cell.get("location") or {}
            if (
                loc.get("decoded")
                or loc.get("byte") != begin
                or cell.get("root_child_index", ordinal + 1) != ordinal + 1
                or cell.get("element", tag) != tag
            ):
                raise ValueError(("source map disagrees with XML", ordinal + 1))
            marker = opening.match(raw, begin)
            if not marker:
                raise ValueError("missing XML start tag")
            pending = (begin, marker.end(), raw[marker.end() - 2 : marker.end()] == b"/>")
        stack.append(tag)

    def end(tag):
        nonlocal pending
        stack.pop()
        if stack not in paths:
            return
        if pending is None:
            raise ValueError("missing direct root element")
        lo, open_end, empty = pending
        if empty:
            # Expat puts the synthetic end event *after* the empty element.
            # Never consume a following </root> or a neighbouring comment.
            hi = open_end
        else:
            close = parser.CurrentByteIndex
            if close < open_end or not raw.startswith(b"</" + tag.encode("utf-8"), close):
                raise ValueError("missing XML end tag")
            # Validated end tags allow whitespace but never attributes.
            hi = raw.find(b">", close) + 1
            if hi <= close:
                raise ValueError("unterminated XML end tag")
        if not 0 <= lo < hi <= len(raw) or (spans and lo < spans[-1][1]):
            raise ValueError("overlapping XML source intervals")
        spans.append((lo, hi))
        pending = None

    def reject_declaration(*args):
        raise ValueError("document type outside native source map")

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.StartDoctypeDeclHandler = reject_declaration
    parser.Parse(raw, True)
    if pending is not None or len(spans) != len(cells):
        raise ValueError("incomplete XML source map")
    return spans


def xml_token_ranges(raw, cells, ends, first, prefix):
    """Map exact native byte intervals to non-overlapping sampled token spans.

    A boundary token belongs to the preceding element when possible. Only
    reserve it for the following element if that element has no other token.
    Zero-width decoder continuations never become standalone credit positions.
    """
    from bisect import bisect_left, bisect_right

    if (
        first < 0
        or prefix < 0
        or not len(ends)
        or ends[0] < 0
        or ends[-1] < prefix + len(raw)
        or any(a > b for a, b in zip(ends, ends[1:]))
    ):
        raise ValueError("invalid sampled byte endpoints")
    spans = [
        (bisect_right(ends, prefix + a), bisect_left(ends, prefix + b) + 1)
        for a, b in xml_cell_ranges(raw, cells)
    ]
    # Work backwards only when consecutive tags actually touch the same token.
    # This also handles several consecutive shared boundaries without moving a
    # span to a position outside the element. No new token may be invented.
    cap = len(ends)
    for i in range(len(spans) - 1, -1, -1):
        lo, hi = spans[i]
        if hi > cap:
            if cap <= lo:
                raise ValueError("indivisible token covers multiple complete XML elements")
            hi = bisect_left(ends, ends[cap - 1]) + 1
            if hi <= lo:
                raise ValueError("invalid sampled XML span")
            spans[i] = (lo, hi)
        cap = hi - 1
    last = 0
    for i, (lo, hi) in enumerate(spans):
        lo = max(last, lo)
        if not lo < hi:
            raise ValueError("invalid sampled XML span")
        spans[i] = (first + lo, first + hi)
        last = hi
    return spans


def locate(answer, co, byte_counts, first, aliases=None):
    """Half-open response indices. Project exact XML boundaries onto the immutable token stream."""
    raw = answer.strip().encode("utf-8")
    prefix = len(answer.encode("utf-8")) - len(answer.lstrip().encode("utf-8"))
    ends = np.cumsum(byte_counts, dtype=np.int64).tolist()
    if not ends or ends[-1] != len(answer.encode("utf-8")):
        raise ValueError("sampled byte count mismatch")
    cells = co.source_map["pages"][0]["cells"]
    spans = {}
    limits = xml_token_ranges(raw, cells, ends, first, prefix)
    for cell, span in zip(cells, limits, strict=True):
        name = cell["original_id"] or (aliases or {}).get(cell["root_child_index"])
        if not name or name in spans:
            raise ValueError(("unbound or duplicate source", cell["root_child_index"]))
        spans[name] = span
    return spans


def sampled_bytes(ids, tokenizer, first, answer):
    chunks = [tokenizer.model.decode_single_token_bytes(int(i)) for i in ids[first:-1]]
    if chunks and b"".join(chunks) == answer.encode("utf-8"):
        return [len(chunk) for chunk in chunks]
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    pieces = [dec.decode(chunk) for chunk in chunks]
    if not pieces:
        raise ValueError("empty XML")
    pieces[-1] += dec.decode(b"", final=True)
    if "".join(pieces) != answer:
        raise ValueError("action IDs disagree with the XML")
    return [len(x.encode("utf8")) for x in pieces]


NUMERIC_STYLE = frozenset(
    "opacity textOpacity strokeOpacity fillOpacity fontSize strokeWidth rotation "
    "endSize startSize entryX entryY entryDx entryDy exitX exitY exitDx exitDy "
    "arcSize spacing spacingTop spacingBottom spacingLeft spacingRight perimeterSpacing "
    "sourcePerimeterSpacing targetPerimeterSpacing labelWidth arrowWidth arrowSize".split()
)
NUMERIC_TAGS = ("mxGeometry", "mxPoint", "mxRectangle", "mxGraphModel")
NUMERIC_ATTRS = ("x", "y", "width", "height", "pageWidth", "pageHeight")


def invalid_number(raw):
    # Python float accepts underscores and Unicode digits that the native
    # numeric reader treats as invalid or truncated.
    if isinstance(raw, str) and ("_" in raw or not raw.strip().isascii()):
        return True
    try:
        value = float(raw)
        return not math.isfinite(value) or abs(value) > 2147483647
    except (OverflowError, ValueError):
        return True


def scalar_list(name, raw):
    """The native editor reads spacing from the leading scalar. Preserve the original bytes.

    Extra values in a compact spacing list must themselves be bounded, finite
    ASCII integers. Never use a numeric prefix to repair geometry or a URL,
    and never reinterpret the list as four rendered margins.
    """
    if name != "spacing":
        return False
    if re.fullmatch(r"[ \t\r\n0-9+-]+", raw) is None:
        return False
    fields = raw.split()
    return 2 <= len(fields) <= 4 and all(
        re.fullmatch(r"[+-]?[0-9]+", v) and not invalid_number(v) for v in fields
    )


def _pointed_crop_error(data, canvas, status, node, starts):
    """Read positions from the original Expat start events, never from reserialized text.
    All experiments below use private attribute dictionaries. No trial edit can be scored.
    """
    import html
    from copy import copy
    from drawio.compiler import meanflow_crop as crops

    loc = {}
    for (n, tag), el in zip(starts, node.iter(), strict=True):
        if tag != el.tag:
            return []
        loc[el] = n

    def at(el):
        return {
            k.decode("utf8"): (a, b, ln)
            for k, a, b, ln in attributes(data, loc[el])
            if k.decode("utf8") in el.attrib
        }

    def fork(el):
        q = copy(el)
        q.attrib = dict(el.attrib)
        return q

    def code(t):
        try:
            crops.parse_cell(t, canvas)
        except crops.CropError as error:
            return error.code
        return "pass"

    if status == "crop_layer":
        model = node[0][0] if node.tag == "mxfile" else node
        root = model[0]
        rules = ({"id": "0"}, {"id": "1", "parent": "0"})
        if len(root) < 3 or any(
            root[i].tag != "mxCell" or any(root[i].get(k) != v for k, v in rule.items())
            for i, rule in enumerate(rules)
        ):
            return []
        ids = [q.get("id") for q in root if q.get("id") is not None]
        if len(ids) != len(set(ids)):
            return []
        # Only extra attributes on the two structural layer declarations.
        # First prove that removing the set resolves this exact failure.
        trial = fork(model)
        trial[0] = fork(root)
        rejected = []
        for i, rule in enumerate(rules):
            trial[0][i] = fork(root[i])
            fields = at(root[i])
            for k in root[i].attrib.keys() - rule.keys():
                if k not in fields:
                    return []
                trial[0][i].attrib.pop(k)
                a, b, _ = fields[k]
                rejected.append((a, a + len(k.encode("utf8")), "crop"))
        if not rejected:
            return []
        try:
            crops.inspect_document(trial, canvas)
        except crops.CropError as exc:
            if exc.code == "crop_layer":
                return []
        return rejected
    out = []
    for el in node.iter("mxCell"):
        style = html.unescape(el.get("style", ""))
        if not (crops.KEY.search(style) or crops.SHAPE.search(style)):
            continue
        if code(el) != status or len(el) != 1 or el[0].tag != "mxGeometry":
            continue
        ge = el[0]
        trial = fork(el)
        probe = fork(ge)
        trial[0] = probe
        slots = at(ge)
        marks = []
        if status == "crop_number":
            # A missing number has no generated value to debit. For present
            # values, only touch the quoted content, not its valid neighbours.
            for k in ("x", "y", "width", "height"):
                if k not in slots or re.fullmatch(crops.NUMBER, ge.get(k, "")):
                    continue
                _, end, n = slots[k]
                if n and data[end - 1 - n : end - 1] == ge.get(k, "").encode("utf8"):
                    start = end - 1 - n
                    value = ge.get(k)
                    # The unsigned part of an otherwise valid coordinate need
                    # not receive any debit when the sign alone is disallowed.
                    stop = (
                        start + 1
                        if value[:1] in ("+", "-") and re.fullmatch(crops.NUMBER, value[1:])
                        else end - 1
                    )
                    marks.append((start, stop, "crop"))
                    probe.set(k, "0" if k in ("x", "y") else "1")
        elif status == "crop_geometry":
            # Missing fields alone have no source token. The format prohibits
            # any nested element or non-schema attribute on a crop geometry.
            for k in ge.attrib.keys() - {"x", "y", "width", "height", "as"}:
                if k in slots:
                    a, b, _ = slots[k]
                    marks.append((a, a + len(k.encode("utf8")), "crop"))
                    probe.attrib.pop(k)
            for child in ge:
                n = loc[child]
                tag = child.tag.encode("utf8")
                if data[n : n + 1 + len(tag)] == b"<" + tag:
                    marks.append((n + 1, n + 1 + len(tag), "crop"))
            if len(ge):
                probe[:] = []
        if marks and code(trial) != status:
            out.extend(marks)
    return out


def bad_style_fields(style):
    pos = 0
    for field in style.split(";"):
        name, sep, raw = field.partition("=")
        if (
            sep
            and name.strip() in NUMERIC_STYLE
            and raw.strip()
            and invalid_number(raw)
            and not scalar_list(name.strip(), raw)
        ):
            yield pos, pos + len(field)
        pos += len(field) + 1


def valid_numbers(xml):
    """Validate style and geometry before rendering an otherwise safe document."""
    import xml.etree.ElementTree as ET

    for el in ET.fromstring(xml).iter():
        if el.tag in NUMERIC_TAGS and any(invalid_number(el.get(k)) for k in NUMERIC_ATTRS if k in el.attrib):
            return False
        if el.tag == "mxCell" and any(bad_style_fields(el.get("style", ""))):
            return False
    return True


def checked_native(text, canvas):
    # The parser names failures by exception class. Never turn a
    # library/OS fault into an XML rejection.
    if invalid_encoding(text):
        return None, None, "declaration"
    co, pg, why = fmt.native(text, canvas)
    if why.endswith("Error") and why not in ("CompileError", "ParseError", "UnicodeEncodeError"):
        raise RuntimeError("unexpected native compiler fault: " + why)
    return co, pg, why


def attributes(raw, start):
    """Attribute byte offsets on a real opening tag, never a comment or tooltip."""
    import re

    pattern = rb"""<[^<>"']*(?:(?:"[^"]*"|'[^']*')[^<>"']*)*>"""
    # Match each attribute with a unique opening quote to avoid backtracking on long inputs.
    opening = re.compile(pattern).match(raw, start)
    if opening is None:
        return
    for attr in re.finditer(rb"""([^\s<>=/"']+)\s*=\s*("[^"]*"|'[^']*')""", opening[0]):
        yield attr[1], start + attr.start(), start + attr.end(), len(attr[2]) - 2


def xml_fields(answer, element, attribute):
    """Get real source locations only after native XML safety validation."""
    from xml.parsers import expat

    prefix = len(answer.encode()) - len(answer.lstrip().encode())
    raw = answer.strip().encode()
    parser = expat.ParserCreate()
    fields = []

    def start(name, attrs):
        if name != element or attribute not in attrs:
            return
        for key, a, b, _ in attributes(raw, parser.CurrentByteIndex):
            if key == attribute.encode():
                fields.append((prefix + a, prefix + b, attrs[attribute]))
                break

    parser.StartElementHandler = start
    parser.Parse(raw, True)
    return fields


def syntax_regions(answer, canvas, first, ends):
    """Re-run the canonical expat repair, never trust an arbitrary archived offset."""
    from meanflow_component import one_edit

    if "<!" in answer or checked_native(answer, tuple(canvas))[2] != "ParseError":
        return []
    raw = answer.strip().encode()
    offset = len(answer.encode()) - len(answer.lstrip().encode())
    shift = 0
    verified = []
    for _ in range(65):
        edit = one_edit(raw)
        if edit == "ok":
            break
        if not edit:
            return []
        start, end, replacement, kind = edit
        lo = first + bisect.bisect_right(ends, start + shift + offset)
        hi = first + bisect.bisect_left(ends, end + shift + offset) + 1
        if lo >= hi:
            return []
        verified.append((lo, hi, kind))
        raw = raw[:start] + replacement + raw[end:]
        shift += end - start - len(replacement)
    else:
        return []
    if not verified or checked_native(raw.decode(), tuple(canvas))[2] != "pass":
        return []
    return verified


def geometry_regions(answer):
    from xml.parsers import expat

    prefix = len(answer.encode()) - len(answer.lstrip().encode())
    data = answer.strip().encode()
    parser = expat.ParserCreate()
    fields = []

    def start(tag, attrs):
        if tag not in NUMERIC_TAGS and tag != "mxCell":
            return
        for key, a, b, _ in attributes(data, parser.CurrentByteIndex):
            k = key.decode()
            if k not in attrs:
                continue
            val = attrs[k]
            if tag in NUMERIC_TAGS and k in NUMERIC_ATTRS and invalid_number(val):
                fields.append((a, b))
            if tag == "mxCell" and k == "style":
                encoded = val.encode()
                # Never guess byte offsets for normalized whitespace or entities.
                if data[b - 1 - len(encoded) : b - 1] != encoded:
                    continue
                head = b - 1 - len(encoded)
                for i, j in bad_style_fields(val):
                    fields.append((head + len(val[:i].encode()), head + len(val[:j].encode())))

    parser.StartElementHandler = start
    parser.Parse(data, True)
    return [(a + prefix, b + prefix) for a, b in fields]


def _bind_previous(rec, result, tokenizer, canvas, gold_n, answer=None):
    """Verified model errors only. Unverifiable and indivisible evidence stays neutral."""
    if rec.get("stop_reason") != "eos" or rec.get("canonical_status") != result["status"]:
        return
    first = rec["body_start"]
    end = rec["completion_tokens"] + rec["forced_n"] - 1
    if end <= first or gold_n < 1 or tokenizer is None or "ids" not in rec:
        return
    status = result["status"]
    crop_failure = status in ("crop_only", "crop_page", "crop_budget", "crop_bounds", "crop_count")
    if crop_failure and (rec.get("picture_targets") != 0 or rec.get("ignored_images") != 0):
        return
    if status == "ParseError":
        repair = rec.get("repair")
        if not repair or not 0 < repair.get("quality", 0) <= 1:
            return
    elif not crop_failure and status not in ("invalid_background", "invalid_geometry"):
        return
    if answer is None:
        answer = tokenizer.decode(
            list(map(int, rec["ids"][first:-1])),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    counts = sampled_bytes(rec["ids"], tokenizer, first, answer)
    ends = np.cumsum(counts, dtype=np.int64).tolist()
    rejected = []

    def mark(a, b, kind):
        rejected.append((first + bisect.bisect_right(ends, a), first + bisect.bisect_left(ends, b) + 1, kind))

    if status == "ParseError":
        parsed = syntax_regions(answer, canvas, first, ends)
        if not parsed or [tuple(x) for x in repair.get("regions", ())] != parsed:
            return
        rejected = [(a, b, "syntax") for a, b, _ in parsed]
    else:
        why = checked_native(answer, tuple(canvas))[2]
        if crop_failure:
            if why != status:
                raise ValueError("rejected XML verdict mismatch")
            for a, b, style in xml_fields(answer, "mxCell", "style"):
                if any(
                    crop.SPEC.fullmatch(v.partition("=")[2].strip())
                    for v in style.split(";")
                    if v.partition("=")[0].strip() == "image"
                ):
                    mark(a, b, "crop")
        elif status == "invalid_background" and why in ("pass", status):
            from meanflow_paper import background, InvalidBackground

            for a, b, colour in xml_fields(answer, "mxGraphModel", "background"):
                try:
                    background(colour)
                except InvalidBackground:
                    mark(a, b, "background")
        elif status == "invalid_geometry" and why in ("pass", status, "CompileError"):
            for a, b in geometry_regions(answer):
                mark(a, b, "geometry")
    unique = []
    for a, b, kind in sorted(rejected):
        if not first <= a < b <= end:
            raise ValueError("invalid rejection source")
        if unique and a < unique[-1][1]:
            lo, hi, _ = unique[-1]
            unique[-1] = (lo, max(hi, b), kind)
        else:
            unique.append((a, b, kind))
    if unique:
        result.update(rejected_spans=unique, gold_n=gold_n)


def arrow_tokens(answer, co, sizes, first, aliases, spans, pred):
    """Map each separately sampled arrow in one label to its own paint.
    Several letters on the very same token retain a single, joint credit.
    """
    import html, re
    from meanflow_score import VECTORS, rotate

    glyphs = defaultdict(list)
    for p in pred:
        if p.symbol:
            glyphs[p.owner].append(p)
    multiple = {name for name, parts in glyphs.items() if len(parts) > 1}
    if not multiple:
        return {}
    raw = answer.encode()
    offset = len(raw) - len(answer.lstrip().encode())
    ends = np.cumsum(sizes, dtype=np.int64).tolist()
    fields = {}
    pattern = re.compile(
        b"(?:&(?:amp;)?(?:#(?:[xX][0-9a-fA-F]+|[0-9]+)|[a-zA-Z][a-zA-Z0-9]+);|"
        + b"|".join(c.encode() for c in VECTORS)
        + b")"
    )
    for cell in co.source_map["pages"][0]["cells"]:
        name = cell["original_id"] or aliases.get(cell["root_child_index"])
        if name not in multiple:
            continue
        parts = glyphs[name]
        deg = float(parts[0].style.get("rotation") or 0) % 360
        axis = rotate((1, 0), deg)
        if axis[int(abs(axis[1]) > abs(axis[0]))] < 0:
            parts = parts[::-1]
        low, high = spans[name]
        for key, _, end, size in attributes(raw, offset + cell["location"]["byte"]):
            if key not in (b"value", b"label") or not size:
                continue
            start = end - 1 - size
            letters = []
            for m in pattern.finditer(raw, start, end - 1):
                ch = html.unescape(html.unescape(m[0].decode()))
                if ch in VECTORS:
                    letters.append((ch, m.start(), m.end()))
            if len(letters) != len(parts):
                continue
            runs = []
            for (ch, a, b), part in zip(letters, parts, strict=True):
                lo = first + bisect.bisect_right(ends, a)
                hi = first + bisect.bisect_left(ends, b) + 1
                if not low <= lo < hi <= high or math.dist(part.vec, rotate(VECTORS[ch], deg)) > 1e-7:
                    break
                if runs and runs[-1][1] > lo:
                    runs[-1][1] = max(runs[-1][1], hi)
                    runs[-1][2].append(part.key)
                else:
                    runs.append([lo, hi, [part.key]])
            else:
                if len(runs) > 1:
                    fields[name] = [low, high, runs]
                break
    return fields


def mixed_labels(answer, co, sizes, first, aliases, spans, result):
    """Keep separable label and geometry credit distinct even if both match.
    The offsets are measured on the original UTF-8 stream, before crop expansion.
    """
    rows = defaultdict(set)
    extra = defaultdict(set)
    for x in result["rows"]:
        if x["pred"] is not None:
            rows[x["pred"]].add(x["text_paint"])
    for x in result["extras"]:
        extra[x["owner"]].add(x["text_paint"])
    names = {k for k in rows if rows[k] | extra.get(k, set()) == {True, False}}
    if not names:
        return {}
    raw = answer.encode()
    lead = len(raw) - len(answer.lstrip().encode())
    ends = np.cumsum(sizes, dtype=np.int64).tolist()
    fields = {}
    for cell in co.source_map["pages"][0]["cells"]:
        k = cell["original_id"] or aliases.get(cell["root_child_index"])
        if k not in names:
            continue
        left = lead + cell["location"]["byte"]
        for key, begin, end, size in attributes(raw, left):
            if key not in (b"value", b"label") or not size:
                continue
            lo, hi = spans[k]
            a = max(lo, first + bisect.bisect_right(ends, begin))
            b = min(hi, first + bisect.bisect_left(ends, end) + 1)
            if lo <= a < b <= hi and (a, b) != (lo, hi):
                fields[k] = (lo, hi, a, b)
            break
    return fields


INPUT_REJECTIONS = frozenset(("invalid_background", "invalid_geometry", "invalid_paint"))


def failure(status):
    return dict(
        status=status,
        reward=0.0,
        rows=[],
        extras=[],
        spans={},
        anchors=[],
        version=VERSION,
        matched=0,
        extra=0,
        base=0.0,
        extra_cost=0.0,
        residual=0.0,
    )


class _InvalidPointMember(Exception):
    """Only a verified prediction failure may cross the Markdown fence."""


def _point_member_failure(exc, runtime, answer, co):
    """Confirm both the pinned editor's deep clone stack and a bad source field."""
    if type(exc).__module__ != "playwright._impl._errors" or type(exc).__name__ != "Error":
        return
    import re
    from playwright.sync_api import Error
    from xml.etree import ElementTree as ET

    if type(exc) is not Error:
        return
    origin = getattr(getattr(runtime, "renderer", None), "origin", None)
    from socket import INADDR_LOOPBACK
    from ipaddress import IPv4Address

    local_origin = "http://" + str(IPv4Address(INADDR_LOOPBACK))
    if not isinstance(origin, str) or not re.fullmatch(re.escape(local_origin) + r":[1-9][0-9]{0,4}", origin):
        return
    lines = str(exc).splitlines()
    if len(lines) != 11 or lines[0] != "Page.evaluate: RangeError: Maximum call stack size exceeded":
        return

    # Chromium may exhaust the stack in the constructor or one clone frame later.
    # The pinned editor reports source locations or 1:1 depending on the build.
    def frame(line, function, source):
        prefix = "at " + function + " (" + origin + "/mxgraph/src/" + source + ".js:"
        return re.fullmatch(re.escape(prefix) + r"[1-9][0-9]*:[1-9][0-9]*\)", line.strip())

    stack = lines[1:]
    for ctor in ("mxGeometry", "mxCell"):
        if frame(stack[0], "new " + ctor, "model/" + ctor):
            stack = stack[1:]
            break
    else:
        ctor = "clone"
    if not all(frame(line, "Object.clone", "util/mxUtils") for line in stack):
        return

    # Check the sampled XML, not a previous browser document, an inserted
    # background or an arbitrary extension elsewhere in the tree.
    root = ET.fromstring(answer.strip())
    model = root if root.tag == "mxGraphModel" else root.find("diagram/mxGraphModel")
    children = model.find("root") if model is not None else None
    sources = co.source_map["pages"][0]["cells"]
    if children is None or len(children) != len(sources):
        return
    arrays = members = 0
    for source in sources:
        index = source["root_child_index"]
        if not 1 <= index <= len(children):
            return
        outer = children[index - 1]
        if outer.tag != source["element"] or (outer.get("id") or "") != (source["original_id"] or ""):
            return
        if outer.tag != "mxCell":
            inner = outer.findall("mxCell")
            if len(inner) != 1:
                return
            outer = inner[0]
        for points in outer.findall("mxGeometry[@as='geometry']/Array[@as='points']"):
            count = len(points.findall("mxCell"))
            if count:
                arrays += 1
                members += count
    if members:
        return ctor, arrays, members


class _NegativeVertexSize(Exception):
    """Private signal so this rejection cannot turn into a wrapped ParseError."""


def _negative_vertex_evidence(gold, pred, co, aliases, answer, pack):
    """Only called after the pinned V3.1 scorer rejected geometry or colour."""
    import hashlib
    from xml.etree import ElementTree as ET

    # Mirror score's input checks. No gold error, unrelated invalid field,
    # duplicate part or empty visual target can become a prediction rejection.
    bad = []
    for seq in (gold, pred):
        if len({a.key for a in seq}) != len(seq):
            return
        for a in seq:
            size = a.intrinsic_size
            if (
                a.area < 0
                or a.ink < 0
                or (a.axis_ratio is not None and not -1 <= a.axis_ratio <= 1)
                or not all(map(math.isfinite, (*a.box, *a.rgb, a.area, a.ink, *a.texture, *a.vec)))
                or (size and (len(size) != 2 or not all(map(math.isfinite, size))))
            ):
                return
            if size and min(size) < 0:
                if seq is gold or a.kind != "node" or a.symbol or a.text_paint:
                    return
                bad.append(a)
    if not bad or not any(a.area > 0 for a in gold):
        return

    # Join the same source identities as locate(), including anonymous cells.
    # Only the direct vertex geometry may prove a bad axis, never a nested
    # rectangle, waypoint, style, label, generated paper or a different owner.
    sources = {}
    for s in co.source_map["pages"][0]["cells"]:
        name = s["original_id"] or aliases.get(s["root_child_index"])
        if not name or name in sources:
            return
        sources[name] = s
    native = {}
    for c in pack[0]["cells"]:
        if c["id"] in native:
            return
        native[c["id"]] = c
    root = ET.fromstring(answer.strip())
    model = root if root.tag == "mxGraphModel" else root.find("diagram/mxGraphModel")
    children = model.find("root") if model is not None else None
    if children is None or len(children) != len(sources):
        return
    evidence = []
    for a in bad:
        s, c = sources.get(a.owner), native.get(a.owner)
        if not s or not c or c["kind"] != "vertex" or not c.get("bbox"):
            return
        index = s["root_child_index"]
        if not 1 <= index <= len(children):
            return
        el = children[index - 1]
        if el.tag != s["element"] or (el.get("id") or "") != (s["original_id"] or ""):
            return
        if el.tag != "mxCell":
            inner = el.findall("mxCell")
            if len(inner) != 1:
                return
            el = inner[0]
        geom = el.findall("mxGeometry[@as='geometry']")
        if el.get("vertex") != "1" or el.get("edge", "0") != "0" or len(geom) != 1:
            return
        for j, dim in enumerate(a.intrinsic_size):
            if dim < 0:
                field = ("width", "height")[j]
                raw = geom[0].get(field)
                if raw is None or invalid_number(raw) or not float(raw) == c["bbox"][2 + j] == dim:
                    return
                # IDs are generated text. Never log an ID, label or source fragment.
                evidence.append(
                    (
                        hashlib.sha256(a.owner.encode()).hexdigest()[:16],
                        a.kind,
                        field,
                        float(raw),
                        type(dim).__name__,
                    )
                )
    return evidence


def evaluate(runtime, gold, answer, canvas, image, byte_counts, first, stop="eos", scale=1):
    if stop != "eos":
        return failure(stop)
    view = envelope(answer, byte_counts, first)
    try:
        if view is None:
            return _score_xml(runtime, gold, answer, canvas, image, byte_counts, first, stop, scale)
        r = _score_xml(runtime, gold, view["text"], canvas, image, view["counts"], view["first"], stop, scale)
    except (_NegativeVertexSize, _InvalidPointMember):
        return failure("invalid_geometry")
    if r["status"] != "pass":
        return failure("ParseError")
    r.update(
        wrapped=True,
        format_spans=view["markers"],
        shared_markers=view["shared"],
        gold_n=sum(a.area > 0 for a in gold),
        body_bytes=view["body_bytes"],
    )
    return r


def _score_xml(runtime, gold, answer, canvas, image, byte_counts, first, stop="eos", scale=1):
    from meanflow_layers import layer_pack, frame

    if stop != "eos":
        return failure(stop)
    co, pg, why = checked_native(answer, tuple(canvas))
    if why != "pass":
        return failure(why)
    if not valid_numbers(answer):
        return failure("invalid_geometry")
    # Use the native compiler's crop limits, editability and isolation guard. Fail closed on render errors.
    from meanflow_paper import paper, InvalidBackground, InvalidGeometry
    from meanflow_pdd_input import UnsupportedResource

    view = frame(*canvas, s=scale)
    try:
        payload = crop.materialize(answer, image, tuple(canvas)).decode()
        payload, aliases = render_origins(payload, co)
        payload, paper_id = paper(payload, view)
        try:
            pack = layer_pack(runtime, payload, view)
        except Exception as exc:
            evidence = _point_member_failure(exc, runtime, answer, co)
            if not evidence:
                raise
            import sys

            print(
                "V3.1 invalid_geometry cell_in_points ctor/arrays/members",
                evidence,
                file=sys.stderr,
                flush=True,
            )
            raise _InvalidPointMember from exc
    except InvalidBackground:
        return failure("invalid_background")
    except InvalidGeometry:
        return failure("invalid_geometry")
    except UnsupportedResource:
        return failure("invalid_paint")
    except crop.CropError as exc:
        # Mapping/export failures AFTER a validated crop are compiler faults.
        if exc.code in ("crop_mapping", "crop_output"):
            raise
        return failure(exc.code)
    pred = items(pack)
    try:
        result = score(gold, pred)
    except ValueError as exc:
        if type(exc) is not ValueError or exc.args != ("invalid geometry or colour",):
            raise
        evidence = _negative_vertex_evidence(gold, pred, co, aliases, answer, pack)
        if not evidence:
            raise
        import sys

        print(
            "V3.1 invalid_geometry negative_vertex_size owner_sha16/kind/axis/raw/type",
            len(evidence),
            evidence[:4],
            file=sys.stderr,
            flush=True,
        )
        raise _NegativeVertexSize from exc
    if byte_counts is None:
        result.update(status="pass", layer_mae=pack[0]["mae"])
        return result
    located = locate(answer, co, byte_counts, first, aliases)
    if paper_id is not None:
        # A declared canvas colour belongs to that attribute, not to any sampled cell.
        fields = xml_fields(answer, "mxGraphModel", "background")
        if not fields:
            return failure("invalid_background")
        begin, end, _ = fields[0]
        ends = np.cumsum(byte_counts, dtype=np.int64).tolist()
        lo = first + bisect.bisect_right(ends, begin)
        hi = first + bisect.bisect_left(ends, end) + 1
        # A shared boundary token belongs to the first real cell. No double debit.
        hi = min(hi, min(a for a, b in located.values()))
        if not first <= lo < hi or paper_id in located:
            raise ValueError("page attribute has no source")
        located[paper_id] = (lo, hi)
    result["text_spans"] = mixed_labels(answer, co, byte_counts, first, aliases, located, result)
    result["glyph_spans"] = arrow_tokens(answer, co, byte_counts, first, aliases, located, pred)
    ids = {a.owner for a in pred}
    if not ids.issubset(located):
        raise ValueError(("orphan source", ids - set(located)))
    result.update(
        status="pass",
        spans={k: v for k, v in located.items() if k in ids},
        boxes={a.owner: a.box for a in reversed(pred)},
        part_boxes={a.key: a.box for a in pred},
        labels={a.owner: a.label for a in pred},
        layer_mae=pack[0]["mae"],
    )
    return result


# Z is dimensionless, but the two input rewards are bounded in [0, 1].
# Limit amplification of sub-point noise. Re-normalization may reduce a large
# mixed vector, never inflate a tiny signal back to unit variance.
STD_FLOOR = 0.01


def standard(values, axis=0, floor=STD_FLOOR):
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all() or not math.isfinite(floor) or floor <= 0:
        raise ValueError("nonfinite reward or invalid normalization scale")
    sd = x.std(axis=axis, keepdims=True)
    return np.divide(
        x - x.mean(axis=axis, keepdims=True),
        np.maximum(sd, floor),
        out=np.zeros_like(x),
        where=np.ptp(x, axis=axis, keepdims=True) > 0,
    )


def target_columns(sample):
    rows = sample["rows"]
    info = {
        x["key"]: (
            x["w"],
            x.get("kind"),
            x.get("owner"),
            tuple(x.get("box", ())),
            x.get("label"),
            x.get("area"),
        )
        for x in rows
    }
    if len(info) != len(rows) or any(not math.isfinite(x[0]) or x[0] <= 0 for x in info.values()):
        raise ValueError("invalid target columns")
    return info


def part_credit(rows, extra, table, denominator):
    """Attribute only the loss of a surplus, never the success of other objects.
    With the assignment fixed, G / G_without - 1 = -owner_cost / (1 + E + R).
    This relative change has a continuous extension when the base reward is zero.
    """
    debit = math.fsum(x["cost"] for x in extra)
    if not rows:
        if not extra:
            return dict(local=0.0, mix=0.0, adv=0.0, kind="anchor")
        relative = -debit / denominator
        return dict(local=0.0, mix=relative, adv=relative, kind="extra")
    weight = math.fsum(x["w"] for x in rows)

    # Only indivisible content (e.g. multiple glyphs in one sampled token)
    # uses joint attribution. Split geometry and label whenever the source allows.
    def average(k):
        matched = math.fsum(x["w"] * table[x["key"]][k] for x in rows)
        return (matched - (debit if k != "local" else 0.0)) / (weight + debit)

    return dict(local=average("local"), mix=average("mix"), adv=average("adv"), kind="match")


def group(results, lam=0.6, renorm=True):
    """One prompt, one immutable target. Missing gold parts contribute zero in valid rows."""
    if not 0 <= lam <= 2 or not results:
        raise ValueError("weight or group")
    if any(x["version"] != VERSION for x in results):
        raise ValueError("mixed reward versions")
    valid = np.array([r["status"] == "pass" for r in results], bool)
    g = np.asarray([r["reward"] for r in results], np.float64)
    if not np.isfinite(g).all() or np.any((g < 0) | (g > 1)) or np.any(g[~valid] != 0):
        raise ValueError("invalid global score")
    z = standard(g)
    selected = [r for r in results if r["status"] == "pass"]
    columns = target_columns(selected[0]) if selected else {}
    keys = sorted(columns)
    q = np.zeros((len(results), len(keys)), np.float64)
    for i, r in enumerate(results):
        if not valid[i]:
            if r["rows"] or r["spans"] or r["extras"]:
                raise ValueError("invalid sample contains visual credit")
            continue
        if target_columns(r) != columns or r.get("target_digest") != selected[0].get("target_digest"):
            raise ValueError("gold target mismatch")
        values = {x["key"]: x["q"] for x in r["rows"]}
        q[i] = [values[k] for k in keys]
    if np.any((q < 0) | (q > 1)) or not np.isfinite(q).all():
        raise ValueError("invalid local quality")
    local = np.zeros_like(q)
    if selected and keys:
        local[valid] = standard(q[valid])
    mixed = z[:, None] + lam * local
    final = standard(mixed, floor=1.0) if renorm and keys else mixed
    out = []
    for i, r in enumerate(results):
        table = {
            k: dict(local=float(local[i, j]), mix=float(mixed[i, j]), adv=float(final[i, j]))
            for j, k in enumerate(keys)
        }
        owned, extras = defaultdict(list), defaultdict(list)
        for c in r["rows"]:
            if c["pred"] is not None:
                owned[c["pred"]].append(c)
        for x in r["extras"]:
            if not math.isfinite(x["cost"]) or x["cost"] <= 0:
                raise ValueError("invalid surplus cost")
            extras[x["owner"]].append(x)
        if (set(owned) | set(extras) | set(r.get("anchors", ()))) - set(r["spans"]):
            raise ValueError("missing token span for a scored object")
        cost = math.fsum(x["cost"] for x in r["extras"])
        if not math.isclose(cost, r.get("extra_cost", 0.0), rel_tol=1e-11, abs_tol=1e-12):
            raise ValueError("surplus cost mismatch")
        residual = r.get("residual", 0.0)
        if not math.isfinite(residual) or residual < 0:
            raise ValueError("invalid residual cost")
        if "residual" in r or any("pred_mass" in x for x in r["rows"]):
            if any(
                "pred_mass" not in x
                or not math.isfinite(x["pred_mass"])
                or x["pred_mass"] < 0
                or (x["pred"] is None) != (x["pred_mass"] == 0)
                for x in r["rows"]
            ):
                raise ValueError("invalid prediction mass")
            check = math.fsum(x["pred_mass"] * (1.0 - x["q"]) ** 2 for x in r["rows"])
            if not math.isclose(residual, check, rel_tol=1e-11, abs_tol=1e-12):
                raise ValueError("residual cost mismatch")
        denominator = 1.0 + cost + residual
        cells = {}
        for name, span in r["spans"].items():
            rows, extra = owned[name], extras[name]
            if not rows and not extra and name not in r.get("anchors", ()):
                raise ValueError(("untracked owner", name))
            piece = r.get("text_spans", {}).get(name)
            # A byte-grid replay may replace spans by archived token intervals.
            # Never silently use byte offsets as token offsets in that case.
            if piece and tuple(piece[:2]) == tuple(span):
                textrows = [x for x in rows if x["text_paint"]]
                nontext = [x for x in rows if not x["text_paint"]]
                textextra = [x for x in extra if x["text_paint"]]
                other = [x for x in extra if not x["text_paint"]]
                cell = part_credit(nontext, other, table, denominator)
                value = part_credit(textrows, textextra, table, denominator)
                cell["value"] = dict(lo=piece[2], hi=piece[3], **value)
                cell["kind"] = "mixed"
            else:
                cell = part_credit(rows, extra, table, denominator)
            glyphs = r.get("glyph_spans", {}).get(name)
            if glyphs and tuple(glyphs[:2]) == tuple(span):
                units = []
                seen = set()
                by_key = {x["part"]: x for x in rows}
                other_key = {x["part"]: x for x in extra}
                end = span[0]
                for a, b, parts in glyphs[2]:
                    if not end <= a < b <= span[1] or not parts or seen.intersection(parts):
                        raise ValueError("invalid glyph spans")
                    end = b
                    seen.update(parts)
                    direct = part_credit(
                        [by_key[k] for k in parts if k in by_key],
                        [other_key[k] for k in parts if k in other_key],
                        table,
                        denominator,
                    )
                    units.append(dict(lo=a, hi=b, **direct))
                if not (seen - (set(by_key) | set(other_key))) or name in r.get("anchors", ()):
                    cell["glyphs"] = units
                else:
                    raise ValueError("untracked glyph")
            cells[name] = cell
        out.append(dict(global_z=float(z[i]), cells=cells, table=table, all_invalid=not bool(selected)))
    return out


def tail_cost(excess):
    return 0.25 * math.log2(max(1.0, excess / 8192.0))


def stages(rec, r, credit):
    """Vector for the response, never prompt or padding. Length costs are independent of lambda."""
    n = rec["completion_tokens"] + rec["forced_n"]
    start = rec["body_start"]
    z = credit["global_z"]
    think = rec["sampled_think"] if "sampled_think" in rec else rec["think_tokens"]
    if think + rec["forced_n"] != start:
        raise ValueError("invalid thought boundary")
    mask = np.ones(n, dtype=np.float64)
    mask[rec["first_n"] : rec["first_n"] + rec["forced_n"]] = 0.0
    local = np.zeros(n)
    mix = np.full(n, z)
    adv = mix.copy()
    used = np.zeros(n, bool)
    for name, (a, b) in r["spans"].items():
        assert start <= a < b <= n - int(rec["stop_reason"] == "eos") and not used[a:b].any()
        used[a:b] = True
        cell = credit["cells"][name]
        local[a:b] = cell["local"]
        mix[a:b] = cell["mix"]
        adv[a:b] = cell["adv"]
        if "value" in cell:
            v = cell["value"]
            l, h = v["lo"], v["hi"]
            if not a <= l < h <= b:
                raise ValueError("label outside owner")
            local[l:h], mix[l:h], adv[l:h] = v["local"], v["mix"], v["adv"]
        for unit in cell.get("glyphs", ()):
            l, h = unit["lo"], unit["hi"]
            if not a <= l < h <= b:
                raise ValueError("glyph outside owner")
            local[l:h], mix[l:h], adv[l:h] = unit["local"], unit["mix"], unit["adv"]
    if r["status"] != "pass":
        adv -= dict(length=0.25, abort=0.5).get(rec["stop_reason"], 0.0)
        if rec.get("syntax_relief") and z < 0:
            bad = adv.copy()
            adv *= 1 - rec["syntax_relief"]
            for a, b, _ in rec["repair"]["regions"]:
                adv[a:b] = bad[a:b]
        if credit.get("all_invalid") and r.get("rejected_spans"):
            if z != 0.0 or r["gold_n"] < 1 or rec["stop_reason"] != "eos":
                raise ValueError("unverified failure signal")
            spans = r["rejected_spans"]
            debit = -1.0 / (r["gold_n"] + len(spans))
            for a, b, kind in spans:
                if not start <= a < b < n or kind not in (
                    "syntax",
                    "structure",
                    "fence",
                    "crop",
                    "background",
                    "geometry",
                ):
                    raise ValueError("rejection outside sampled XML")
                mix[a:b] = adv[a:b] = debit
    if r.get("format_spans"):
        if not r.get("wrapped") or r["status"] != "pass" or rec["stop_reason"] != "eos" or r["gold_n"] < 1:
            raise ValueError("format provenance")
        # One invalid wrapper, with two delimiters. Use the existing unit cost
        # on verifiable delimiter tokens only, outside the XML component mix.
        last = start
        for a, b, tag in r["format_spans"]:
            if tag != "fence" or not last <= a < b < n or used[a:b].any() or not mask[a:b].all():
                raise ValueError("format marker overlaps XML or a system token")
            mix[a:b] = adv[a:b] = -1.0 / (r["gold_n"] + 1)
            last = b
    pre = adv.copy()
    pre[:think] *= 0.2
    cost = np.zeros(n)
    if rec["thought_excess"]:
        cost[: rec["thought_content"]] = 0.2 * rec["thought_cost"]
        # Only sampled over-budget thinking receives the tail cost.
        excess = rec["thought_excess"]
        a, b = rec["thought_content"] - excess, rec["thought_content"]
        assert 0 < a < b <= think and a == rec["thought_budget"]
        cost[a:b] += 0.2 * tail_cost(excess)
    if rec["body_excess"]:
        end = start + rec["body_content"]
        cost[end - rec["body_excess"] : end] = rec["body_cost"]
    adjusted = (pre - cost) * mask
    if not math.isfinite(rec["length_scale"]) or rec["length_scale"] <= 0:
        raise ValueError("invalid length scale")
    final = adjusted * rec["length_scale"]
    assert np.isfinite(final).all() and np.all(final[mask == 0] == 0.0)
    return dict(local=local, mix=mix, adv=adv, pre=pre, cost=cost, adjusted=adjusted, final=final, mask=mask)


def apply(sample, staged, scale=1.0):
    """Attach to objective_v59.prepare's CPU sample before VersionedHead. Never add V1 residuals again."""
    import torch

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("loss scale")
    tensor = sample["token_adv"]
    mask = sample["loss_mask"]
    if tensor.dtype != torch.float32 or tensor.device.type != "cpu":
        raise TypeError("actor CPU float32 required")
    if tuple(tensor.shape) != staged["final"].shape or not np.array_equal(mask.numpy(), staged["mask"]):
        raise ValueError("actor mask or shape mismatch")
    tensor.copy_(torch.from_numpy((staged["final"] * scale).astype(np.float32)))
    return sample


"""Source-preserving XML views for the model, parser and training tensor."""

import re
from xml.parsers import expat
from xml.etree import ElementTree as ET

# Exactly one whole XML code block. No loose regex that scans for inner XML.
# Horizontal space outside delimiters is harmless. Newlines in the payload stay.
_OPEN = re.compile(rb"\A[ \t\r\n]*" + b"\x60" * 3 + rb"(?:xml)?[ \t]*\r?\n", re.ASCII | re.I)
_CLOSE = re.compile(rb"\r?\n[ \t]*" + b"\x60" * 3 + rb"[ \t\r\n]*\Z")
_MID = re.compile(rb"(?m)^[ \t]*" + b"\x60" * 3)
_XMLDECL = re.compile(rb"^<\?xml\b[^?]*\?>", re.I)


def _decode(tok, seq):
    return tok.decode(list(map(int, seq)), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def attributed_body(text, ids, tok, end_id, system):
    """Only the generation caller knows if an insertion really occurred.
    In particular do not infer provenance from one LF or from a textual tag.
    """
    if system is None:
        return text, None
    if not isinstance(system, (tuple, list)) or len(system) != 2:
        raise ValueError("missing forced bounds")
    start, n = system
    if type(start) is not int or type(n) is not int or start < 0 or n < 1 or start + n > len(ids):
        raise ValueError("bad forced bounds")
    closure = "\n</think>\n"
    expected = tok.encode(closure, add_special_tokens=False)
    if (
        n != len(expected)
        or list(map(int, ids[start : start + n])) != expected
        or expected.count(end_id) != 1
        or ids.index(end_id) != start + expected.index(end_id)
        or _decode(tok, expected) != closure
    ):
        raise ValueError("mismatched system closure")
    cut = start + n
    value = _decode(tok, ids[cut:])
    suffix = closure.partition("</think>")[2]
    if text != suffix + value:
        raise ValueError("system suffix and model text disagree")
    return value, cut


def _token_span(ends, lo, hi, first):
    if not 0 <= lo < hi <= ends[-1]:
        raise ValueError("invalid source span")
    return first + bisect.bisect_right(ends, lo), first + bisect.bisect_left(ends, hi) + 1


def _ends(counts, length):
    import itertools

    if not counts or any(int(x) != x or x < 0 for x in counts):
        raise ValueError("invalid token widths")
    ends = list(itertools.accumulate(map(int, counts)))
    if ends[-1] != length:
        raise ValueError("body and widths disagree")
    return ends


def envelope(text, counts=None, first=0):
    if not text.lstrip(" \t\r\n").startswith("\x60" * 3):
        return None
    b = text.encode("utf-8")
    prefix = _OPEN.match(b)
    if prefix is None:
        return None
    # Find the last marker once, so trailing whitespace does not cause quadratic work.
    marker = b.rfind(b"\x60" * 3)
    end = b.rfind(b"\n", 0, marker)
    if end < 0:
        return None
    if end and b[end - 1] == 13:
        end -= 1
    if not _CLOSE.fullmatch(b[end:]):
        return None
    a = prefix.end()
    if a >= end or not b[a:end].strip() or _MID.search(b[a:end]):
        return None
    v = b[a:end]
    body = v.decode("utf-8")
    m1 = b.find(b"\x60" * 3)
    m2 = b.find(b"\x60" * 3, end)
    lang = m1 + 3
    if b[lang : lang + 3].lower() == b"xml":
        lang += 3
    result = dict(text=body, first=first, counts=None, markers=[], body_bytes=[a, end], shared=0)
    if counts is None:
        return result
    ends = _ends(counts, len(b))
    left, right = _token_span(ends, a, end, 0)
    # Intersect the actual token bytes with the body. Never create a new token.
    widths = [min(end, ends[i]) - max(a, ends[i - 1] if i else 0) for i in range(left, right)]
    if sum(widths) != len(v) or not widths or min(widths) < 0:
        raise ValueError("slice count mismatch")
    spans = []
    for lo, hi in [(m1, lang), (m2, m2 + 3)]:
        start, stop = _token_span(ends, lo, hi, 0)
        p, q = (start, min(stop, left)) if lo < a else (max(start, right), stop)
        if q > p:
            spans.append([p + first, q + first, "fence"])
        result["shared"] += (stop - start) - max(0, q - p)
    result.update(counts=widths, first=first + left, markers=spans)
    return result


def _parse_fault(data):
    """Point to the first invalid XML transition. No imagined edit or missing token."""
    if re.search(rb"<!\s*(?:DOCTYPE|ENTITY)\b", data, re.I):
        return []
    # Never attempt alternate byte encodings. The emitter and offsets use UTF-8.
    decl = _XMLDECL.match(data)
    if (
        decl
        and b"encoding" in decl[0].lower()
        and not re.search(rb"""encoding\s*=\s*['"]utf-?8['"]""", decl[0], re.I)
    ):
        return []
    p = expat.ParserCreate()
    stack = []
    p.StartElementHandler = lambda name, attrs: stack.append(name.encode())
    p.EndElementHandler = lambda name: stack.pop()
    try:
        p.Parse(data, True)
    except expat.ExpatError as error:
        n = p.ErrorByteIndex
        if not 0 <= n < len(data):
            return []
        # Duplicate attribute or mismatched closing element, extra document,
        # invalid entity, illegal XML token. Do not punish truncation/missing text.
        if error.code not in (4, 7, 8, 9, 11, 14, 16):
            return []
        token = re.match(rb"[A-Za-z_:][A-Za-z0-9_.:\-]*", data[n:])
        if error.code in (7, 8):
            if not token:
                return []
            if error.code == 7:
                if not stack:
                    return []
                offset = 0
                for a, b in zip(token[0], stack[-1]):
                    if a != b:
                        break
                    offset += 1
                if offset == len(token[0]):
                    # The closing name is a strict prefix. There is no emitted
                    # mismatching character; the following space or ">" is valid.
                    return []
                n += offset
                if n >= len(data):
                    return []
                return [(n, n + 1, "syntax")]
            return [(n, n + len(token[0]), "syntax")]
        if error.code in (11, 14, 16):
            # Expat may point to the opening "<" for a bad entity in an attribute.
            # Reproduce that parser error on exactly one entity before assigning it.
            values = []
            if data[n : n + 1] == b"&":
                values = [(n, len(data))]
            elif data[n : n + 1] == b"<":
                values = [(b - length - 1, b - 1) for _, _, b, length in attributes(data, n)]
            for start, end in values:
                for ref in re.finditer(rb"&[^;&<>\s]+;", data[start:end]):
                    probe = expat.ParserCreate()
                    try:
                        probe.Parse(b"<e>" + ref[0] + b"</e>", True)
                    except expat.ExpatError as isolated:
                        if isolated.code == error.code:
                            return [(start + ref.start(), start + ref.end(), "syntax")]
                        return []
            return []
        if data[n : n + 1] in b" \t\r\n":
            return []
        return [(n, n + 1, "syntax")]
    return []


def _structure_fault(data):
    from meanflow_graph_critic import compile_bytes
    from drawio.compiler.source import CompileError

    if re.search(rb"<!\s*(?:DOCTYPE|ENTITY)\b", data, re.I):
        return []
    try:
        compile_bytes(data)
    except CompileError as exc:
        root_issue = any(t.code == "model_root" for t in exc.diagnostics)
        if root_issue and all(t.code in ("model_root", "unresolved_parent") for t in exc.diagnostics):
            # When the layer table is absent every otherwise valid parent="1"
            # looks unresolved. Until </root> a later cell could still define it.
            # Mark that one observed closing transition, never all consumers.
            root = ET.fromstring(data)
            table = (
                root.find("root") if root.tag == "mxGraphModel" else root.find("diagram/mxGraphModel/root")
            )
            if (
                table is None
                or not len(table)
                or any(c.tag != "mxCell" or c.get("parent") is None for c in table)
            ):
                return []
            parser = expat.ParserCreate()
            tags = []

            def finish(tag):
                if tag == "root":
                    tags.append(parser.CurrentByteIndex)

            parser.EndElementHandler = finish
            parser.Parse(data, True)
            if len(tags) != 1 or not data[tags[0] :].startswith(b"</root"):
                return []
            return [(tags[0] + 2, tags[0] + 6, "structure")]
        out = []
        for t in exc.diagnostics:
            if root_issue and t.code == "unresolved_parent":
                continue
            loc = t.loc
            if not loc or loc.decoded or loc.byte is None:
                continue
            n = loc.byte
            if not 0 <= n < len(data):
                continue
            if t.code == "user_object_without_cell":
                # Self-contained empty tag. An unclosed element may be an omission.
                m = re.match(rb"<[a-zA-Z_][a-zA-Z0-9_.:-]*\s*/>", data[n:])
                if m:
                    out.append((n, n + len(m[0]), "structure"))
            elif t.attribute and t.code in (
                "vertex_and_edge",
                "unresolved_parent",
                "unresolved_source",
                "unresolved_target",
                "duplicate_id",
            ):
                key = t.attribute.encode()
                m = re.match(rb"""([^\s<>=/"']+)\s*=\s*("[^"]*"|'[^']*')""", data[n:])
                if m and m[1] == key:
                    out.append((n, n + len(m[0]), "structure"))
        return out
    return []


def _bad_image_fields(data, opening, element, canvas):
    """Find only independently disproved fields on an otherwise valid image.

    Never widen the parser's accepted grammar. Every retained field is accepted
    by the real parser, each flagged addition reproduced crop_style, and the
    exact surviving fields in their original order must parse together.
    """
    from copy import copy
    from drawio.compiler import meanflow_crop as crops

    fields = [
        (end - length - 1, end - 1) for key, _, end, length in attributes(data, opening) if key == b"style"
    ]
    if len(fields) != 1:
        return []
    offset, end = fields[0]
    raw = data[offset:end]
    if raw != element.get("style", "").encode("utf8"):
        # XML entities or normalization altered offsets. Do not guess.
        return []
    parts = []
    start = 0
    for body in raw.split(b";"):
        if body.strip():
            parts.append((body, offset + start, offset + start + len(body)))
        start += len(body) + 1
    if not parts:
        return []
    shape = next(
        (i for i, (s, _, _) in enumerate(parts) if s.startswith(b"shape=") or (i == 0 and s == b"image")),
        None,
    )
    image = next((i for i, (s, _, _) in enumerate(parts) if s.startswith(b"image=")), None)
    if shape is None or image is None:
        return []
    core = {shape, image}
    trial = copy(element)
    # ElementTree shallow copies share the attribute mapping. Keep the input immutable.
    trial.attrib = dict(element.attrib)

    def status(indices):
        style = b";".join(parts[i][0] for i in sorted(indices))
        trial.set("style", style.decode("utf8"))
        try:
            crops.parse_cell(trial, canvas)
        except crops.CropError as error:
            return error.code
        return "pass"

    if status(core) != "pass":
        return []
    keep = set(core)
    invalid = []
    # A valid crop has a bounded number of optional attributes. Do not
    # repeatedly submit the full untrusted string with one field removed.
    for i, (_, a, b) in enumerate(parts):
        if i in core:
            continue
        code = status(keep | {i})
        if code == "pass":
            keep.add(i)
        elif code == "crop_style":
            invalid.append((a, b, "crop"))
        else:
            return []
    return invalid if status(keep) == "pass" else []


def _crop_fault(data, canvas, status):
    from drawio.compiler import meanflow_crop as crops
    import html

    if re.search(rb"<!\s*(?:DOCTYPE|ENTITY)\b", data, re.I):
        return []
    p = expat.ParserCreate()
    starts = []
    p.StartElementHandler = lambda tag, a: starts.append((p.CurrentByteIndex, tag))
    p.Parse(data, True)
    node = ET.fromstring(data)
    if status in ("crop_layer", "crop_number", "crop_geometry"):
        return _pointed_crop_error(data, canvas, status, node, starts)
    out = []
    for (n, tag), el in zip(starts, node.iter(), strict=True):
        if tag != "mxCell" or el.tag != tag:
            continue
        style = html.unescape(el.get("style", ""))
        if not (crops.KEY.search(style) or crops.SHAPE.search(style)):
            continue
        try:
            crops.parse_cell(el, canvas)
        except crops.CropError as error:
            if error.code != status:
                continue
            if status == "crop_style":
                out.extend(_bad_image_fields(data, n, el, canvas))
                continue
            if error.code != "crop_cell":
                continue
            # A missing attribute alone is insufficient; only charge an explicit
            # invalid image instruction. Never debit an unrelated valid crop.
            for name, a, b, length in attributes(data, n):
                if name != b"style":
                    continue
                raw = data[b - length - 1 : b - 1]
                # Entity semicolons belong to the encoding. Do not split
                # the raw attribute when XML normalization changed offsets.
                if raw != el.get("style", "").encode("utf8"):
                    continue
                pos = b - length - 1
                for m in re.finditer(rb"(?:^|;)\s*(image\s*=[^;]*|shape\s*=\s*image\s*)(?=;|$)", raw, re.I):
                    field = m[1]
                    key, _, val = field.partition(b"=")
                    if key.strip().lower() == b"image" and not crops.SPEC.fullmatch(
                        val.strip().decode("utf8")
                    ):
                        out.append((pos + m.start(1), pos + m.end(1), "crop"))
                    if key.strip().lower() == b"shape" and not crops.KEY.search(style):
                        out.append((pos + m.start(1), pos + m.end(1), "crop"))
    return out


def prove_rejection(text, status, canvas, counts, first):
    """Strict recheck against the actual model answer. A renderer exception never comes here."""
    if status not in (
        "ParseError",
        "CompileError",
        "crop_cell",
        "crop_style",
        "crop_number",
        "crop_layer",
        "crop_geometry",
    ):
        return []
    if checked_native(text, tuple(canvas))[2] != status:
        return []
    b = text.encode()
    if not b.strip():
        return []
    ends = _ends(counts, len(b))
    v = envelope(text, counts, first)
    if v:
        return v["markers"]
    # The native parser uses str.strip(), so compute exact UTF-8 prefix bytes.
    data = text.strip().encode()
    offset = len(b) - len(text.lstrip().encode())
    if status == "ParseError":
        diagnostics = _parse_fault(data)
    elif status == "CompileError":
        diagnostics = _structure_fault(data)
    else:
        diagnostics = _crop_fault(data, tuple(canvas), status)
    valid = []
    for a, z, label in sorted(set(diagnostics)):
        lo, hi = _token_span(ends, offset + a, offset + z, first)
        if valid and lo < valid[-1][1]:
            valid[-1][1] = max(hi, valid[-1][1])
        else:
            valid.append([lo, hi, label])
    return valid


def bind_rejection(rec, result, tokenizer, canvas, gold_n, answer=None):
    _bind_previous(rec, result, tokenizer, canvas, gold_n, answer)
    if (
        result.get("rejected_spans")
        or (result["status"] == "ParseError" and (rec.get("repair") or {}).get("regions"))
        or rec.get("stop_reason") != "eos"
        or rec.get("canonical_status") != result["status"]
    ):
        return
    if (
        result["status"]
        not in (
            "ParseError",
            "CompileError",
            "crop_cell",
            "crop_style",
            "crop_number",
            "crop_layer",
            "crop_geometry",
        )
        or gold_n < 1
        or tokenizer is None
        or "ids" not in rec
    ):
        return
    first = rec["body_start"]
    ids = rec["ids"]
    if first >= len(ids) - 1:
        return
    if rec["forced_n"]:
        if first != rec["first_n"] + rec["forced_n"]:
            raise ValueError("uncertain provenance")
        suffix = ids[rec["first_n"] : first]
        if _decode(tokenizer, suffix) != "\n</think>\n":
            raise ValueError("uncertain system span")
    # compile_group provides decoded text and may deliberately provide only
    # a raw byte tokenizer. sampled_bytes checks every ID against that text.
    model = answer if answer is not None else _decode(tokenizer, ids[first:-1])
    counts = sampled_bytes(ids, tokenizer, first, model)
    marks = prove_rejection(model, result["status"], canvas, counts, first)
    if marks:
        result.update(rejected_spans=marks, gold_n=gold_n)


def invalid_encoding(text):
    # Token bytes are UTF-8. A competing XML encoding could reinterpret
    # both the source offsets and the data fed to the native compiler.
    decl = re.match(r"^<\?xml\s+[^?]*\?>", text.lstrip().removeprefix("\ufeff"), re.I)
    if not decl:
        return False
    return any(
        name.lower() not in ("utf-8", "utf8")
        for _, name in re.findall(r"""encoding\s*=\s*(["'])(.*?)\1""", decl[0], re.I)
    )
