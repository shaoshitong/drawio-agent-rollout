"""Train, score and evaluate editable XML through the existing semantic compiler."""

from functools import lru_cache
import hashlib, json
from pathlib import Path
from meanflow_runtime import score_path, episode as safe_episode
import meanflow_graph_critic as graph
import meanflow_pdd_score as scoring
from meanflow_component import verified_edit
import meanflow_markup63 as fmt
from drawio.compiler import meanflow_crop as crop
from drawio.compare import meanflow_picture as pictures
from rl.critic import _detect_think_loop
from meanflow_batch_v11 import write_json
import meanflow_eval_v15 as evaluation
from meanflow_stream_v35 import rollout_one
from meanflow_trace_v76 import version as active


class EditableTarget(graph.CanonicalGraph):
    """Keep the original aligned geometry and anchor lookup. Score only editable cells."""

    def __init__(self, full):
        self.__dict__.update(vars(full))
        self.ignored_images = frozenset(
            v.uid for v in full.nodes if any(str(key).lower() == "image" for key in full.style[v.uid])
        )
        self.image_boxes = tuple(full.box(v) for v in full.nodes if v.uid in self.ignored_images)
        self.nodes = [v for v in full.nodes if v.uid not in self.ignored_images]
        # All 5,344 paired and 32 held-out pages contain editable targets.
        if not self.nodes:
            raise ValueError("Reference has no editable vertices")

    def parent(self, cell):
        uid = super().parent(cell)
        while uid in self.ignored_images:
            uid = super().parent(self.cells[uid])
        return uid


def editable(pred):
    view = EditableTarget(pred) if pred.crop_requests else pred
    if pred.crop_requests:
        assert view.ignored_images == set(pred.crop_requests)
    return view


def score_picture(gt, pg, size, image_path):
    boxes = crop.reference_boxes(gt.image_boxes, size)
    return pictures.compare(boxes, pg.crop_requests, image_path, size)


def convert_row(row):
    return dict(row, prompt_text=fmt.prompt(row["canvas"]))


def generate(row, *args):
    return rollout_one(convert_row(row), *args)


@lru_cache(maxsize=768)
def target(episode, gold, w, h):
    if isinstance(gold, str) and len(gold) == 64 and all(c in "0123456789abcdef" for c in gold):
        assert Path(episode).name == episode and episode not in ("", ".", "..")
        p = score_path("pairs_root") / safe_episode({"episode_id": episode}) / "meanflow.xml"
        xml = p.read_bytes()
        assert hashlib.sha256(xml).hexdigest() == gold
        gt, canvas = graph.compile_gold_bytes(xml, target_canvas=(w, h))
        assert gt is not None and canvas == (float(w), float(h)), ("invalid paired XML", episode)
        return EditableTarget(gt), canvas, gold
    # The original corpus stores lossless compiler IR. Use the official XML
    # serialization as the input to precisely the same XML -> IR compiler.
    ref = graph.compile_ir_jsonl(gold, emit_xml=True, emit_jsonl=False)
    assert ref.report["checks"] and all(ref.report["checks"].values()), episode
    sealed = graph.compile_bytes(ref.xml)
    assert sealed.report["checks"] and all(sealed.report["checks"].values()), episode
    assert len(sealed.document.pages) == 1 and sealed.ir_json == ref.ir_json, episode
    gt = graph.CanonicalGraph(sealed.document.pages[0])
    return EditableTarget(gt), (float(w), float(h)), hashlib.sha256(ref.xml).hexdigest()


def locate(text, ids, tok, eid, co, pg, credit, gold_index, body_start=None):
    # Attribution only. No retokenization of sampled XML. A token at a shared
    # tag boundary belongs to the preceding element. Keep this assignment identical for gold attribution.
    first = ids.index(eid) + 1 if body_start is None else body_start
    raw = text.strip().encode("utf-8")
    raw_prefix = len(text.encode("utf-8")) - len(text.lstrip().encode("utf-8"))
    ends = []
    offset = 0
    for idx in ids[first:]:
        offset += len(tok.model.decode_single_token_bytes(int(idx)))
        ends.append(offset)
    if offset != len(text.encode("utf-8")) or "\ufffd" in text:
        # The actor decodes malformed UTF-8 with replacement. Reconstruct the
        # byte offsets in exactly that decoded string from the original IDs.
        # An incomplete multibyte prefix stays buffered until the next token.
        import codecs

        stream = codecs.getincrementaldecoder("utf-8")("replace")
        ends = []
        parts = []
        offset = 0
        for idx in ids[first:]:
            part = stream.decode(tok.model.decode_single_token_bytes(int(idx)))
            parts.append(part)
            offset += len(part.encode("utf-8"))
            ends.append(offset)
        tail = stream.decode(b"", final=True)
        parts.append(tail)
        assert "".join(parts) == text and ends
        ends[-1] += len(tail.encode("utf-8"))
        assert ends[-1] == len(text.encode("utf-8"))
    by_name = {str(t.name): (float(credit[t.uid]), gold_index.get(t.uid, -1)) for t in pg.nodes + pg.edges}
    cells = co.source_map["pages"][0]["cells"]
    from meanflow_adapter import xml_token_ranges

    limits = xml_token_ranges(raw, cells, ends, first, raw_prefix)
    result = []
    for entry, (a, b) in zip(cells, limits, strict=True):
        name = str(entry.get("id"))
        if name in by_name:
            result.append((a, b, *by_name[name]))
    return result


def judge(
    prompt,
    completions,
    completion_ids,
    stop_reason,
    tokenizer,
    end_think_id,
    episode_id,
    gold_ir_text,
    canvas,
    **kw,
):
    gt, size, digest = target(episode_id, gold_ir_text, *canvas)
    diag = dict.fromkeys(fmt._FIELDS, 0.0)
    diag.update(
        picture=None,
        r_picture=0.0,
        native_graph=None,
        picture_targets=len(crop.reference_boxes(gt.image_boxes, size)),
        ignored_images=len(gt.ignored_images),
        gold_index=[],
        repair=None,
        gold_digest=digest,
        matched_objects=0,
        extra_objects=0,
        matched_correct=0,
        target_objects=len(gt.nodes) + len(gt.edges),
        pred_objects=0,
    )
    if stop_reason == "abort":
        return -1.5, [], diag
    if stop_reason != "eos" or "</think>" not in completions:
        return graph.FAIL_REWARD, [], diag
    think, answer = completions.split("</think>", 1)
    from meanflow_adapter import attributed_body

    answer, body_start = attributed_body(
        answer, completion_ids, tokenizer, end_think_id, kw.get("system_span")
    )
    co, pred, why = fmt.native(answer, size)
    diag["verdict"] = why
    if pred is None:
        if why == "ParseError" and not kw.get("_score_only"):
            diag["repair"] = verified_edit(
                answer,
                completion_ids,
                tokenizer,
                end_think_id,
                gt,
                size,
                lambda text: fmt.native(text, size),
                lambda gt, pred, sz: graph.evaluate_canonical_graphs(gt, editable(pred), sz),
                body_start=body_start,
            )
        return graph.FAIL_REWARD, [], diag
    base, credit, s = graph.evaluate_canonical_graphs(gt, editable(pred), size)
    trusted = kw.get("image_path")
    if trusted is None and pred.crop_requests:
        if (
            not isinstance(episode_id, str)
            or Path(episode_id).name != episode_id
            or episode_id in ("", ".", "..")
        ):
            raise ValueError("Invalid episode")
        paired = (
            isinstance(gold_ir_text, str)
            and len(gold_ir_text) == 64
            and all(c in "0123456789abcdef" for c in gold_ir_text)
        )
        trusted = (
            score_path("pairs_root") / safe_episode({"episode_id": episode_id}) / "image.png"
            if paired
            else evaluation.IMAGES / (episode_id + ".png")
        )
    picture, bound = score_picture(gt, pred, size, trusted)
    diag.update(picture=picture, r_picture=picture["reward"], native_graph=base)
    base = pictures.combine(base, picture, s["coverage"])
    bonus = (
        graph.THINK_BONUS
        if graph.is_high_quality_thinking(think, _detect_think_loop(completions), base)
        else 0.0
    )
    cov = min(1.0, max(0.0, s["matched_objects"] / max(1, s["target_objects"])))
    assert s["reward_version"] == "V1" and scoring.VERSION == "V3.1"
    if kw.get("_score_only"):
        diag.pop("gold_index", None)
        return float(base + bonus), [], diag
    gold_index = s.pop("gold_index")
    diag.update(s)
    diag.update(r_compile=1.0, r_recall=s["recall_score"])
    for k in ("box", "style", "label"):
        diag["r_" + k] = s[k + "_score"] * cov
    assert s["matched_objects"] + s["extra_objects"] == len(credit) == s["pred_objects"]
    # Assign the two domains disjoint ordinal ranges only while locating the original bytes.
    for uid, j in bound.items():
        assert uid not in credit
        credit[uid] = picture["items"][j]["quality"]
        gold_index[uid] = s["target_objects"] + j
    located = locate(
        answer, completion_ids, tokenizer, end_think_id, co, pred, credit, gold_index, body_start
    )
    spans, diag["gold_index"] = pictures.split_locations(located, s["target_objects"], picture)
    if len(located) != len(credit) or len(spans) != s["pred_objects"]:
        raise ValueError(("Incomplete token/graph alignment", episode_id, len(spans), len(credit)))
    diag["located"] = len(spans)
    return float(base + bonus), spans, diag


@lru_cache(maxsize=32)
def eval_xml(gold):
    ref = graph.compile_ir_jsonl(gold, emit_xml=True, emit_jsonl=False)
    assert ref.report["checks"] and all(ref.report["checks"].values())
    return ref.xml


def eval_reference(row, tokenizer):
    import meanflow_pdd_measure as measure

    xml = eval_xml(row["ir_text"])
    view, _, _ = measure.text_for_count(xml, row["canvas"])
    return len(tokenizer.encode(view, add_special_tokens=False))


def _check_fixed_score(rec, good, size):
    """Check the strict model response and the scored V3.1 content separately."""
    from meanflow_adapter import INPUT_REJECTIONS, checked_native, envelope

    d = rec["v3"]
    assert d["strict_format"] == good == bool(rec["r_compile"])
    assert d["G"] == rec["global_reward"] and 0.0 <= d["G"] <= 1.0
    assert d["valid"] == (d["status"] == "pass")
    if d["wrapped"]:
        assert not good and rec["stop_reason"] == "eos" and rec["has_think_close"]
        view = envelope(rec["answer"])
        assert view is not None and d["body_bytes"] == view["body_bytes"]
        assert checked_native(view["text"], size)[2] == "pass" and d["valid"]
    elif d["status"] in INPUT_REJECTIONS:
        assert not d["valid"] and d["G"] == 0.0 and d["matched"] == d["strict"] == d["extra"] == 0
    else:
        assert d["valid"] == good


def run(folder, proc, eid, version):
    import meanflow_pdd_reference as ref

    assert evaluation.core.rollout_one is generate
    evaluation.run(folder, proc, eid, version)
    assert active(evaluation.URL) == version
    details = []
    folder = Path(folder)
    for i, line in enumerate(s for s in evaluation.DB.read_bytes().splitlines() if s.strip()):
        row = json.loads(line)
        rec = json.loads((folder / f"case-{i:02d}.json").read_bytes())
        gt, size, h = target(row["episode_id"], row["ir_text"], *row["canvas"])
        assert row["episode_id"] == rec["episode_id"] and version == rec["version"]
        _, pred, why = fmt.native(rec["answer"], size)
        good = pred is not None and rec["stop_reason"] == "eos" and rec["has_think_close"]
        assert good == bool(rec["r_compile"]), (i, why, rec["stop_reason"])
        v = dict(
            idx=i,
            verdict=why,
            stop=rec["stop_reason"],
            target_objects=len(gt.nodes) + len(gt.edges),
            matched_objects=0,
            matched_correct=0,
            pred_objects=0,
            gold_xml_sha=h,
            ignored_images=len(gt.ignored_images),
            system_prompt_sha=fmt.SYSTEM_SHA,
            user_prompt_sha=hashlib.sha256(fmt.prompt(row["canvas"]).encode()).hexdigest(),
            prompt_sha=hashlib.sha256(
                json.dumps(fmt.messages(fmt.prompt(row["canvas"])), sort_keys=True).encode()
            ).hexdigest(),
        )
        gold = eval_reference(row, proc.tokenizer)
        assert gold > 0 and hashlib.sha256(eval_xml(row["ir_text"])).hexdigest() == h
        body, thought = rec["body_content"], rec["think_content"]
        assert rec["completion_tokens"] == body + thought + int(rec["stop_reason"] == "eos") + int(
            rec["sampled_think_close"]
        )
        v.update(
            gold_tokens=gold,
            thought_budget=ref.allowance(gold),
            thought_content=thought,
            body_content=body,
            body_excess=max(0, body - gold),
            thought_excess=max(0, thought - ref.allowance(gold)),
        )
        if good:
            _, _, stats = graph.evaluate_canonical_graphs(gt, editable(pred), size)
            path = evaluation.IMAGES / (row["episode_id"] + ".png")
            picture, _ = score_picture(gt, pred, size, path)
            assert rec["r_picture"] == picture["reward"] and rec["picture"] == picture
            v.update(picture=picture, native_graph=stats["base_score"], r_picture=picture["reward"])
            if pred.crop_requests:
                xmlname = f"case-{i:02d}.xml"
                output = folder.parent / ("meanflow_exports_" + folder.name[-5:]) / xmlname
                crop.export(rec["answer"], path, size, output)
                v["export"] = {"name": xmlname, "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
            assert abs(stats["recall_score"] - rec["r_recall"]) < 1e-8
            stats.pop("gold_index")
            v.update(stats)
        v["v3"] = rec["v3"]
        v["v1_counts"] = {
            k: v[k] for k in ("target_objects", "matched_objects", "matched_correct", "pred_objects")
        }
        d = rec["v3"]
        _check_fixed_score(rec, good, size)
        v.update(
            reward_version="V3.1",
            target_objects=d["gold"],
            matched_objects=d["matched"],
            matched_correct=d["strict"],
            pred_objects=d["extra"] + d["matched"],
        )
        details.append(v)
    assert len(details) == 32
    totals = {
        k: sum(x[k] for x in details)
        for k in ("matched_objects", "target_objects", "matched_correct", "pred_objects")
    }
    lengths = {
        key: sum(x[key] for x in details) / 32
        for key in (
            "gold_tokens",
            "thought_budget",
            "thought_content",
            "body_content",
            "body_excess",
            "thought_excess",
        )
    }
    lengths.update(
        n_body=sum(x["body_excess"] > 0 for x in details),
        n_thought=sum(x["thought_excess"] > 0 for x in details),
    )
    write_json(
        folder / "comparison.json",
        dict(
            version=version,
            n=32,
            format="xml",
            reference=lengths,
            reward_version=scoring.VERSION,
            reward_commit=scoring.COMMIT,
            diagnostics=details,
            **totals,
        ),
    )
    print("CANONICAL_SCORE", version, totals, flush=True)
