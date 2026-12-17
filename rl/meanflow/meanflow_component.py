"""Same-image, same-gold-component credit. No change to sampling or evaluation."""

import bisect
import math
import re
from xml.parsers import expat
import numpy as np
import meanflow_pdd_cost as costs

PROFILES = costs.reference.CREDIT
END = 248069
ATTR = re.compile(rb"""([A-Za-z_][\w:.-]*)\s*=\s*("[^"]*"|'[^']*')""")


def one_edit(raw):
    """Return one expat-confirmed lexical error, never remove a cell."""
    parser = expat.ParserCreate()
    try:
        parser.Parse(raw, True)
        return "ok"
    except expat.ExpatError as err:
        pos = parser.ErrorByteIndex
        reason = err.code
    if pos < 1 or pos >= len(raw):
        return None
    start = raw.rfind(b"<", 0, pos)
    if start < 0 or not re.match(rb"<[A-Za-z_][\w:.-]*\s", raw[start:]):
        return None
    before = raw[start:pos]
    at = re.match(rb"<[A-Za-z_][\w:.-]*", before).end()
    known = {}
    while at < len(before):
        ws = re.compile(rb"\s+").match(before, at)
        if not ws:
            return None
        at = ws.end()
        m = ATTR.match(before, at)
        if not m:
            break
        known[m[1]] = m[2][1:-1]
        at = m.end()
    if reason == expat.errors.codes[expat.errors.XML_ERROR_DUPLICATE_ATTRIBUTE]:
        m = ATTR.match(raw, pos)
        if at != len(before) or not m or known.get(m[1]) != m[2][1:-1]:
            return None
        return (pos, m.end(), b"", "identical_duplicate")
    if not re.fullmatch(rb"""[A-Za-z_][\w:.-]*\s*=\s*(?:"[^"]*|'[^']*)""", before[at:]):
        return None
    if raw[pos : pos + 1] == b"<":
        return (pos, pos + 1, b"&lt;", "literal_less_than")
    # Expat typically points at the whitespace after the ampersand.
    for j in (pos, pos - 1):
        if raw[j : j + 1] == b"&" and raw[j + 1 : j + 2].isspace():
            return (j, j + 1, b"&amp;", "literal_ampersand")
    return None


def verified_edit(answer, ids, tokenizer, eid, target, size, native, evaluate, body_start=None):
    if eid not in ids or not answer.strip() or "<!" in answer:
        return None
    first = ids.index(eid) + 1 if body_start is None else body_start
    text = answer.encode("utf-8")
    raw = text.strip()
    offset = len(text) - len(text.lstrip())
    edits = []
    shift = 0
    # Work strictly left to right. Original action coordinates stay immutable.
    for _ in range(65):
        edit = one_edit(raw)
        if edit == "ok":
            break
        if not edit:
            return None
        pos, end, replacement, kind = edit
        lo, hi = pos + shift + offset, end + shift + offset
        if edits and lo < edits[-1][1]:
            return None
        edits.append((lo, hi, kind))
        raw = raw[:pos] + replacement + raw[end:]
        shift += end - pos - len(replacement)
    else:
        return None
    if not edits:
        return None
    pieces = [tokenizer.model.decode_single_token_bytes(int(i)) for i in ids[first:]]
    if b"".join(pieces) != text:
        return None
    ends = np.cumsum([len(p) for p in pieces]).tolist()
    regions = []
    for start, end, kind in edits:
        lo = first + bisect.bisect_right(ends, start)
        hi = first + bisect.bisect_left(ends, end) + 1
        if not first <= lo < hi <= len(ids):
            return None
        regions.append([lo, hi, kind])
    _, pred, why = native(raw.decode("utf-8"))
    if pred is None or why != "pass":
        return None
    _, scores, stat = evaluate(target, pred, size)
    q = math.fsum(scores.values()) / max(stat["target_objects"], stat["pred_objects"], 1)
    if not 0 < q <= 1.00000001:
        return None
    return {"kind": "+".join(sorted(set(t[2] for t in regions))), "regions": regions, "quality": min(q, 1.0)}


def think_count(r):
    hits = np.flatnonzero(r["ids"] == END)
    n = min(int(hits[0]) + 1, r["first_n"]) if len(hits) else r["completion_tokens"]
    if r["forced_n"]:
        assert len(hits) and r["first_n"] <= hits[0] < r["first_n"] + r["forced_n"]
    return n


def plan(records, profile, tokenizer=None):
    assert profile == "v31_c6"
    rows = sorted(records, key=lambda r: r["slot"])
    assert [r["slot"] for r in rows] == list(range(1280))
    for r in rows:
        for name in (
            "guard_proposed",
            "guard_slots",
            "geometry_scores",
            "visual_status",
            "visual_distance",
            "visual_missing",
            "visual_n",
            "visual_delta",
            "visual_reason",
        ):
            r.pop(name, None)
    for start in range(0, 1280, 5):
        group = rows[start : start + 5]
        assert all(r["group_idx"] == start // 5 for r in group)
        for r in group:
            r["component_delta"] = [0.0] * len(r["object_spans"])
            r["coverage_delta"] = 0.0
            r["sampled_think"] = think_count(r)
            r["header_mark"] = None
        costs.assign_costs(group, profile)
    mean_n = sum(r["completion_tokens"] for r in rows) / len(rows)
    for r in rows:
        n = r["completion_tokens"]
        assert n > 0 and len(r["ids"]) == n + r["forced_n"]
        t = r["sampled_think"]
        r["weighted_length"] = 0.2 * t + (n - t)
        # The native DDP reducer already divides by sum(n). Convert that
        # denominator to 1280*M_i without changing masks, IS, or optimizer scaling.
        r["length_scale"] = mean_n / r["weighted_length"] if PROFILES[profile][3] else 1.0
        r["syntax_relief"] = 0.0
        if r["repair"]:
            p = r["repair"]
            assert not r["r_compile"] and r["stop_reason"] == "eos" and r["canonical_status"] == "ParseError"
            assert p["regions"] and 0 < p["quality"] <= 1
            for lo, hi, _ in p["regions"]:
                assert t + r["forced_n"] <= lo < hi < len(r["ids"])
            r["syntax_relief"] = PROFILES[profile][2] * p["quality"]
    return rows


def count_flips(delta, adv, t):
    # Thinking starts from 0.2 A. Forced tokens have zero residual throughout.
    return int((adv * (0.2 * adv + delta[:t]) < 0.0).sum() + (adv * (adv + delta[t:]) < 0.0).sum())
