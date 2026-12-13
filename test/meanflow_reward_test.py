"""CPU regressions. Every graph goes through the repository's real compiler."""

import hashlib
import json
from itertools import pairwise
from types import SimpleNamespace
from xml.sax.saxutils import quoteattr

import pytest

from drawio.compiler import compile_bytes, to_ir_jsonl
from drawio.compiler.meanflow_style import effective_style
from rl import critic
from rl import graph_critic as graph
from rl import meanflow_judge as xml
from rl import meanflow_release as release
from rl.meanflow_reward import size_score


def document(style="", text="A", *, edge=None, caption="", x=0, width=100, height=40, extra=""):
    vertex = (
        f'<mxCell parent="1" id="2" vertex="1" value={quoteattr(text)} style={quoteattr(style)}>'
        f'<mxGeometry x="{x}" width="{width}" height="{height}" as="geometry"/></mxCell>'
    )
    line = (
        ""
        if edge is None
        else (
            f'<mxCell parent="1" id="3" edge="1" source="2" value={quoteattr(caption)} style={quoteattr(edge)}>'
            '<mxGeometry relative="1" as="geometry"><mxPoint x="200" y="20" as="targetPoint"/></mxGeometry>'
            "</mxCell>"
        )
    )
    return (
        '<mxfile><diagram name="Page 1"><mxGraphModel pageWidth="200" pageHeight="100"><root>'
        '<mxCell id="0"/><mxCell id="1" parent="0"/>'
        + vertex
        + line
        + extra
        + "</root></mxGraphModel></diagram></mxfile>"
    )


def compiled(text):
    comp = compile_bytes(text.encode())
    assert all(comp.report["checks"].values())
    return graph.CanonicalGraph(comp.document.pages[0])


def stats(a, b, version="V1"):
    return graph.evaluate_canonical_graphs(compiled(a), compiled(b), (200, 100), reward_version=version)[2]


@pytest.mark.parametrize("t", [1.6, 2, 8, 28, 48])
def test_unique_peak(t):
    assert size_score(t, t) == 1
    assert size_score(t, t / 2) == 0.5
    for delta in (0.01, 0.1, 0.6):
        assert size_score(t, t * (1 - delta)) == pytest.approx(size_score(t, t * (1 + delta)))
    for direction in (-1, 1):
        series = [size_score(t, t * (1 + direction * i / 1000)) for i in range(1000)]
        assert all(a > b for a, b in pairwise(series))
    assert size_score(1e-300, 1e300) == 0


@pytest.mark.parametrize("value", ["0", "-1", "NaN", "inf", "-inf", "oops"])
def test_invalid_is_not_a_default(value):
    good = document("fontSize=12")
    bad = document("fontSize=" + value)
    s = stats(good, bad)
    assert s["size_font_count"] == s["size_font_pred_invalid"] == 1
    assert s["size_font_score"] == 0
    assert stats(bad, good)["size_font_gold_unresolved"] == 1
    assert stats(bad, bad)["style_score"] < 1
    json.dumps(s, allow_nan=False)


def test_gold_denominator_and_legacy():
    box = document("fillColor=#123456;strokeWidth=2", "")
    a = document("fillColor=#123456", "")
    b = document("fillColor=#123456;fontSize=12", "")
    assert stats(box, b, "V0")["base_score"] > stats(box, a, "V0")["base_score"]
    assert stats(box, b)["base_score"] == stats(box, a)["base_score"]
    assert stats(box, b)["size_font_count"] == 0
    c = document("fillColor=#123456;strokeWidth=1.5", "")
    assert stats(box, a)["base_score"] < stats(box, c)["base_score"] < stats(box, box)["base_score"]
    assert stats(box, a)["style_score"] == 0.75
    assert stats(box, document("strokeColor=none"))["size_border_score"] == 0
    assert stats(document(), document(text=""))["size_font_pred_missing"] == 1
    assert stats(document(), document("noLabel=1"))["size_font_score"] == 0
    assert stats(document(), document("textOpacity=0"))["size_font_score"] == 0
    for style in ("text", "group", "strokeColor=none", "strokeOpacity=0", "opacity=0", "shape=image"):
        assert stats(document(style), document(style + ";strokeWidth=90"))["size_border_count"] == 0


def test_editor_defaults_order_and_markers():
    a = document("text", edge="", caption="edge")
    b = document(
        "text;fontSize=48;fontSize=12",
        edge="endArrow=classic;endSize=6;fontSize=11;strokeWidth=1",
        caption="edge",
    )
    for x, y in [(a, b), (b, a)]:
        s = stats(x, y)
        assert s["size_font_count"] == 2 and s["size_arrow_count"] == 1
        assert s["style_score"] == s["r_style"] == s["coverage"] == 1
    assert stats(a, document("text", edge="fontSize=22", caption="edge"))["size_font_score"] < 1
    assert stats(document("line"), document("line;strokeWidth=4"))["size_border_score"] == 1
    assert stats(document("strokeWidth=1;line"), document("line;strokeWidth=4"))["size_border_score"] == 1
    assert stats(document(";"), document(";fontSize=11"))["size_border_count"] == 0
    for style in ["endArrow=none", "strokeColor=none", "strokeOpacity=0", "shape=link", "shape=arrow", ";"]:
        s = stats(document(edge=style), document(edge=style + ";endSize=90"))
        assert s["size_arrow_count"] == 0 and s["style_score"] == 1
    for style in ["swimlane", "shape=singleArrow", "shape=flexArrow"]:
        assert stats(document(style), document(style + ";startSize=98;endSize=3"))["size_arrow_count"] == 0
    a = document(edge="startArrow=open;startSize=12;endArrow=block;endSize=28")
    s = stats(a, document(edge="startArrow=none;endArrow=block;endSize=28"))
    assert s["size_arrow_count"] == 2 and s["size_arrow_score"] == 0.5
    assert s["size_arrow_pred_missing"] == 1
    s = stats(a, document(edge="startArrow=open;startSize=12;endArrow=classic;endSize=28"))
    assert s["size_arrow_score"] == 1 and s["style_score"] < 1
    a = compiled(document(edge="shape=flexArrow"))
    assert effective_style(a.edges[0], a.cells).markers["end"][1].value == 18


@pytest.mark.parametrize("size", ["16px", "12pt", "1pc", "100%", "1em", "1rem"])
def test_html_inheritance_and_units(size):
    a = document("html=1;fontSize=16", "XY")
    b = document("html=1;fontSize=16", f'<span style="font-size:{size}">X<b>Y</b></span>')
    assert stats(a, b)["size_font_score"] == 1


def test_fragments_literal_and_visibility():
    label = '<span style="font-size:24px">A</span>B'
    a = document("html=1;fontSize=12", label)
    b = document("html=1;fontSize=12", '<font size="5"><span>A</span></font>B')
    assert stats(a, b)["size_font_score"] == 1
    for pred in ("AB", "<b>A</b>B", "A<span>B</span>" + "<b></b>" * 40):
        assert stats(a, document("html=1", pred))["size_font_score"] == 0.75
    assert stats(a, document("html=1", label[:-1]))["size_font_score"] == 0.5
    bad = document("html=1", '<span style="font-size:var(--unknown)">A</span>')
    assert stats(bad, bad)["size_font_gold_unresolved"] == 1
    assert stats(bad, bad)["size_font_gold_html"] == 1
    assert stats(document("html=1", "<br>"), b)["size_font_count"] == 0
    literal = compiled(document("fontSize=12", label))
    resolved = effective_style(literal.nodes[0], literal.cells)
    assert "<span" in resolved.text and {f.value for f in resolved.fonts} == {12}
    child = (
        '<mxCell id="4" vertex="1" parent="2" value="B" style="fontSize=inherit">'
        '<mxGeometry width="10" height="10" as="geometry"/></mxCell>'
    )
    a = document("fontSize=26", extra=child)
    assert stats(a, a.replace("inherit", "26"))["size_font_score"] == 1
    hidden = a.replace('id="2"', 'id="2" visible="0"')
    assert stats(hidden, hidden)["size_font_count"] == 0
    assert stats(a, hidden)["style_score"] == 0


def test_projection_is_idempotent_and_does_not_move_matches():
    a = compiled(document("fontSize=24;strokeWidth=4", width=200, height=80, x=25))
    b = compiled(document("fontSize=12;strokeWidth=2"))
    for _ in range(2):
        a.align_to_canvas(100, 40)
        s = graph.evaluate_canonical_graphs(a, b, (100, 40))[2]
        assert s["style_score"] == s["box_score"] == 1 and s["gold_style_scale"] == 0.5
    a.align_to_canvas(200, 80)
    assert a.style_scale == 1 and a.box(a.nodes[0])[0] == 0
    rotated = compiled(document("rotation=90", width=100, height=40))
    rotated.align_to_canvas(40, 100)
    assert rotated.style_scale == 1 and rotated.box(rotated.nodes[0])[2] == 40


def test_gold_routes_replay_and_gates(tmp_path):
    data = document("fontSize=18", "标题", edge="endArrow=block")
    content = data.encode()
    ir, problems = to_ir_jsonl(compile_bytes(content).document)
    assert not problems
    path = tmp_path / "meanflow_pair"
    path.mkdir()
    (path / "meanflow.xml").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    a, _, h = xml.target(path.name, digest, 100, 100, pairs_root=tmp_path)
    assert h == digest and a.style_scale == 1
    with pytest.raises(ValueError):
        xml.target(path.name, "f" * 64, 100, 100, pairs_root=tmp_path)
    with pytest.raises(ValueError):
        xml.target("..", digest, 100, 100, pairs_root=tmp_path)
    assert xml.target("example", ir, 50, 20)[0].style_scale == 1
    assert critic._get_target_graph("a", str(path / "meanflow.xml"), "", [50, 20])[0].style_scale == 0.5
    assert critic._get_target_graph("a", str(path / "meanflow.xml"), "", [100, 40])[0].style_scale == 1
    tok = SimpleNamespace(model=SimpleNamespace(decode_single_token_bytes=lambda i: bytes([i])))
    rec = {
        "prompt": "",
        "completions": "</think>" + data,
        "completion_ids": [256, *content],
        "stop_reason": "eos",
        "tokenizer": tok,
        "end_think_id": 256,
        "episode_id": "example",
        "gold_ir_text": ir,
        "canvas": [200, 100],
    }
    score, spans, diag = xml.judge(**rec)
    assert diag["r_compile"] == diag["r_style"] == 1
    assert len(spans) == 2 and 0 < spans[0][0] < spans[0][1] <= spans[1][0]
    assert next(xml.run([rec]))["critic_reward"] == score
    archived = {k: v for k, v in rec.items() if k != "completions"}
    archived.update(answer=data, has_think_close=True)
    replay = next(xml.run([archived]))
    assert replay["answer_only"] and replay["critic_reward"] == score
    with pytest.raises(ValueError):
        xml.judge(**rec, reward_signature=release.signature("V0"))
    for stop, output, cost in [
        ("length", data, -1),
        ("abort", data, -1.5),
        ("eos", "x", -1),
        ("eos", "</think><mxfile>", -1),
        ("eos", "</think><!DOCTYPE mxfile>" + data, -1),
    ]:
        score, spans, diag = xml.judge(**dict(rec, stop_reason=stop, completions=output))
        assert score == cost and not spans and not any(diag[k] for k in xml.FIELDS)
    for v in ("V0", "V1"):
        _, _, diag = critic.meanflow_distill_critic_fn(
            **dict(rec, completions="</think>" + ir, prompt_ids=[], completion_ids=[]),
            reward_version=v,
            reward_signature=release.signature(v),
        )
        assert diag["r_style"] == 1 and diag["reward_v1"] == (v == "V1")


def test_arrow_direction_coverage_and_spurious_markup():
    a = document("text", edge="endArrow=block;endSize=12")
    b = document("text", edge="startArrow=block;startSize=12;endArrow=none")
    assert stats(a, b)["size_arrow_score"] == 0
    assert stats(a, document("text", edge="startArrow=open;endArrow=block;endSize=12"))["style_score"] < 1
    assert stats(document("text"), document())["style_score"] < 1
    assert stats(document("strokeColor=none"), document())["style_score"] < 1
    half = stats(a, document("text"))
    assert half["coverage"] == half["r_style"] == 0.5 and half["style_score"] == 1
    a = document("text;html=1", "AB")
    b = document("text;html=1", '<span style="font-size:12px">A</span>B')
    assert stats(a, b)["size_font_score"] == 1
    assert stats(a, document("text;html=1", '<span style="display:none">AB</span>'))["size_font_score"] == 0


def test_xml_to_gdpo_vector_is_monotone():
    gold = document(edge="endArrow=block;strokeWidth=8;endSize=28")
    ir, _ = to_ir_jsonl(compile_bytes(gold.encode()).document)
    rows = [
        {
            "episode_id": "meanflow",
            "gold_ir_text": ir,
            "canvas": [200, 100],
            "stop_reason": "eos",
            "completions": "</think>" + document(edge=f"endArrow=block;strokeWidth={i};endSize=28"),
        }
        for i in range(1, 9)
    ]
    results = list(xml.run(rows))
    assert all(x["r_style"] < y["r_style"] for x, y in pairwise(results))
    assert all(len({x[k] for x in results}) == 1 for k in xml.FIELDS if k != "r_style")
    assert results[-1]["r_style"] == 1.0
