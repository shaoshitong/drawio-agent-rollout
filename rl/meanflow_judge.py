"""CPU-only editable XML judge. Training and offline replay share the same gate."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import html
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

if __package__:
    from . import graph_critic as graph
    from . import meanflow_release as release
    from .critic import _detect_think_loop
else:
    import graph_critic as graph
    import meanflow_release as release
    from critic import _detect_think_loop

FIELDS = ("r_compile", "r_recall", "r_box", "r_style", "r_label")
_ASSET = re.compile(
    r"(?:<\s*(?:script|img|iframe|embed|object|svg)\b|(?:^|;)\s*image\s*=|"
    r"on(?:load|click|error|mouseover)\s*=|javascript\s*:|url\(\s*https?://)",
    re.IGNORECASE,
)


def native(text):
    """J's admission rules. Do not repair malformed answers or render markup."""
    if not text.strip():
        return None, None, "empty"
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.IGNORECASE):
        return None, None, "declaration"
    try:
        body = text.strip().encode("utf-8")
        root = ET.fromstring(body)
        if root.tag == "mxfile":
            if len(root.findall("diagram")) != 1 or root.find("diagram/mxGraphModel") is None:
                return None, None, "page"
        elif root.tag != "mxGraphModel":
            return None, None, "format"
        for elem in root.iter():
            if elem.tag.lower().rsplit("}", 1)[-1] in {
                "script",
                "iframe",
                "objectembed",
                "embed",
                "foreignobject",
                "image",
            }:
                return None, None, "active"
            for key, value in elem.attrib.items():
                if (
                    key.lower() in ("link", "href", "src", "xlink:href")
                    and value.strip()
                    or _ASSET.search(html.unescape(value))
                ):
                    return None, None, "asset"
        compiled = graph.compile_bytes(body)
        if not _checked(compiled):
            return None, None, "checks"
        if len(compiled.document.pages) != 1:
            return None, None, "no_page"
        pred = graph.CanonicalGraph(compiled.document.pages[0])
        if not pred.nodes:
            return None, None, "no_vertices"
        return compiled, pred, "pass"
    except Exception as exc:  # noqa: BLE001 - J records the compiler exception class as its verdict.
        return None, None, type(exc).__name__


def _checked(compiled):
    checks = compiled.report.get("checks")
    return bool(checks) and all(checks.values())


def target(episode, gold, w, h, *, pairs_root=None):
    """A SHA pins the training XML. Fixed evaluation uses lossless compiler IR."""
    if re.fullmatch("[a-f0-9]{64}", gold):
        root = pairs_root or os.environ.get("MEANFLOW_PAIRS_ROOT")
        if not root or not episode or Path(episode).name != episode or episode in (".", ".."):
            raise ValueError("Expected a pairs root and one episode directory name")
        path = (Path(root) / episode / "meanflow.xml").resolve()
        if not path.is_relative_to(Path(root).resolve()):
            raise ValueError("Gold path outside pairs root")
        return _target(path, gold, w, h)
    return _target(None, gold, w, h)


@lru_cache(maxsize=768)
def _target(path, gold, w, h):
    if path is not None:
        xml = path.read_bytes()
        if hashlib.sha256(xml).hexdigest() != gold:
            raise ValueError("Gold XML checksum mismatch")
        # Compile exactly the bytes that were verified, even on a shared mount.
        gt, canvas = graph.compile_gold_bytes(xml, (w, h))
        if gt is None or canvas != (float(w), float(h)):
            raise ValueError("Invalid paired XML or canvas")
    else:
        ref = graph.compile_ir_jsonl(gold, emit_xml=True, emit_jsonl=False)
        if not _checked(ref):
            raise ValueError("Invalid gold IR")
        xml = ref.xml
        sealed = graph.compile_bytes(xml)
        if not _checked(sealed) or len(sealed.document.pages) != 1 or sealed.ir_json != ref.ir_json:
            raise ValueError("Gold IR failed the XML round trip")
        gt = graph.CanonicalGraph(sealed.document.pages[0])
    return gt, (float(w), float(h)), hashlib.sha256(xml).hexdigest()


def _locate(text, ids, tokenizer, end_id, compiled, pred, credit):
    """Use byte boundaries from the source map and the actual sampled tokens."""
    first = ids.index(end_id) + 1
    raw = text.strip().encode()
    prefix = len(text.encode()) - len(text.lstrip().encode())
    ends, offset = [], 0
    for token in ids[first:]:
        offset += len(tokenizer.model.decode_single_token_bytes(int(token)))
        ends.append(offset)
    if offset != len(text.encode()):
        return []
    scores = {str(c.name): credit[c.uid] for c in pred.nodes + pred.edges}
    entries = compiled.source_map["pages"][0]["cells"]
    spans = []
    for i, entry in enumerate(entries):
        name = str(entry.get("id"))
        if name not in scores:
            continue
        start = (entry.get("location") or {}).get("byte")
        end = len(raw) if i + 1 == len(entries) else (entries[i + 1].get("location") or {}).get("byte")
        if start is None or end is None or not 0 <= start < end <= len(raw):
            continue
        region = raw[start:end].split(b"</root>", 1)[0].rstrip()
        lo = first + bisect.bisect_right(ends, prefix + start)
        hi = first + bisect.bisect_left(ends, prefix + start + len(region)) + 1
        if spans:
            lo = max(lo, spans[-1][1])
        if first <= lo < hi <= len(ids):
            spans.append((lo, hi, scores[name]))
    return spans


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
    *,
    pairs_root=None,
    reward_version="V1",
    reward_signature=None,
    **kwargs,
):
    """Pass completion_ids=None for offline XML without sampled token IDs."""
    signature = release.signature(reward_version)
    if reward_signature is not None:
        release.verify(reward_version, reward_signature)
    gt, size, digest = target(episode_id, gold_ir_text, *canvas, pairs_root=pairs_root)
    diag = dict.fromkeys(FIELDS, 0.0)
    diag.update(
        reward_signature=signature,
        reward_version=reward_version,
        gold_digest=digest,
        matched_objects=0,
        extra_objects=0,
        matched_correct=0,
        pred_objects=0,
        target_objects=len(gt.nodes) + len(gt.edges),
    )
    if stop_reason == "abort":
        return -1.5, [], diag
    if stop_reason != "eos" or "</think>" not in completions:
        return graph.FAIL_REWARD, [], diag
    think, answer = completions.split("</think>", 1)
    compiled, pred, diag["verdict"] = native(answer)
    if pred is None:
        return graph.FAIL_REWARD, [], diag
    base, credit, stats = graph.evaluate_canonical_graphs(gt, pred, size, reward_version=reward_version)
    bonus = (
        graph.THINK_BONUS
        if graph.is_high_quality_thinking(think, _detect_think_loop(completions), base)
        else 0.0
    )
    diag.update(stats)
    diag.update(r_compile=1.0, r_recall=stats["recall_score"], think_bonus=bonus)
    for key in ("box", "label"):
        diag["r_" + key] = stats[key + "_score"] * stats["coverage"]
    spans = (
        []
        if completion_ids is None
        else _locate(answer, completion_ids, tokenizer, end_think_id, compiled, pred, credit)
    )
    diag["located"] = len(spans)
    return float(base + bonus), spans, diag


def run(records, *, reward_version="V1", pairs_root=None):
    """Rescore stored answers only. Never sample new tokens or borrow old scores."""
    for row in records:
        # Archived answers omit the reasoning text. Keep that distinction explicit.
        answer_only = "completions" not in row
        if answer_only:
            completion = "</think>" + row["answer"] if row["has_think_close"] else ""
        else:
            completion = row["completions"]
        reward, _, diag = judge(
            "",
            completion,
            None,
            row["stop_reason"],
            None,
            None,
            row["episode_id"],
            row["gold_ir_text"],
            row["canvas"],
            pairs_root=pairs_root,
            reward_version=reward_version,
        )
        yield dict(diag, episode_id=row["episode_id"], critic_reward=reward, answer_only=answer_only)


def main():
    parser = argparse.ArgumentParser(description="Rescore saved XML completions from JSONL on stdin.")
    parser.add_argument("--version", choices=("V0", "V1"), default="V1")
    parser.add_argument("--pairs-root", type=Path)
    args = parser.parse_args()
    records = (json.loads(line) for line in sys.stdin if line.strip())
    for result in run(records, reward_version=args.version, pairs_root=args.pairs_root):
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
