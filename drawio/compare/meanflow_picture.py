"""Image-only correspondences. Editable V1 matching never sees a predicted crop as a vertex."""

from __future__ import annotations
from collections import OrderedDict
import math
from pathlib import Path
from threading import Lock
import numpy as np
from PIL import Image, ImageChops
from drawio.compiler.meanflow_crop import (
    read_source,
    rect,
    frame_size,
    MAX_CROPS,
    MAX_SINGLE_PERCENT,
    MAX_UNION_PERCENT,
    MAX_TOTAL_AREA,
)

IMAGE_WEIGHT = 0.20
OMIT_COST = 0.25
EXTRA_COST = 1.0
SCHEMA = "explicit-crop-v1"


def policy():
    return dict(
        name=SCHEMA,
        command="image=crop(x,y,width,height)",
        frame="source PNG pixels",
        count=MAX_CROPS,
        single_exclusive_percent=MAX_SINGLE_PERCENT,
        union_exclusive_percent=MAX_UNION_PERCENT,
        max_total_area=MAX_TOTAL_AREA,
        reference="visible aligned gold rectangles, unique after pixel rounding",
        assignment="one-to-one maximum of source IoU times destination IoU",
        content="1 - mean absolute difference of RGB divided by 255",
        score="2 * source_iou * destination_iou * content - 1",
        missing=-OMIT_COST,
        unmatched=-EXTRA_COST,
        weight=IMAGE_WEIGHT,
        units="post-GDPO. Missing and negative items affect sampled thinking x0.2, XML and EOS. Positive credit only on matching crop spans, scaled by editable coverage",
    )


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    hit = max(0.0, min(x + w, u + s) - max(x, u)) * max(0.0, min(y + h, v + t) - max(y, v))
    return hit / (w * h + s * t - hit) if hit else 0.0


# Share a read-only PNG among the eight samples for an episode. Never cache by predicted coordinates.
_cache = OrderedDict()
_locks = tuple(Lock() for j in range(16))
_mutex = Lock()


def surface(path, canvas):
    if path is None:
        raise ValueError("Missing trusted input image for scoring")
    path = Path(path)
    st = path.stat()
    key = (path, st.st_ino, st.st_size, st.st_mtime_ns, tuple(canvas))
    with _locks[hash(key) % len(_locks)]:
        with _mutex:
            if key in _cache:
                _cache.move_to_end(key)
                return _cache[key]
        value = read_source(path, canvas)
        with _mutex:
            _cache[key] = value
            while len(_cache) > 12:
                _cache.popitem(last=False)
        return value


def rgb_error(pixels, source, gold):
    # The right side is fixed by the training target, never by the placement chosen by the answer.
    expected = pixels.crop(rect(gold))
    actual = pixels.crop(rect(source))
    if actual.size != expected.size:
        actual = actual.resize(expected.size, resample=Image.Resampling.BILINEAR)
    bins = ImageChops.difference(expected, actual).histogram()
    error = sum((j % 256) * n for j, n in enumerate(bins))
    return error / (3 * 255 * expected.width * expected.height)


def compare(gold, reqs, image_path, canvas):
    from meanflow_graph_critic import _assignment

    frame = frame_size(canvas)
    ids = list(reqs)
    # Standalone image indices never reuse V1 node or edge IDs.
    n = len(gold)
    m = len(ids)
    score = np.zeros((n, m), np.float64)
    for i, b in enumerate(gold):
        for j, uid in enumerate(ids):
            item = reqs[uid]
            score[i, j] = iou(b, item.source) * iou(b, item.dest)
    pairs = {j: i for i, j in _assignment(score, 0.0)}
    pixels = surface(image_path, frame) if pairs else None
    parts = []
    bound = {}
    for j, uid in enumerate(ids):
        r = reqs[uid]
        i = pairs.get(j, -1)
        if i >= 0:
            a = iou(r.source, gold[i])
            b = iou(r.dest, gold[i])
            error = rgb_error(pixels, r.source, gold[i])
            quality = a * b * (1.0 - error)
            signed = 2.0 * quality - 1.0
        else:
            a = b = quality = 0.0
            error = None
            signed = -EXTRA_COST
        if not (-1.0 <= signed <= 1.0 and math.isfinite(signed)):
            raise ArithmeticError("Nonfinite image credit")
        row = dict(
            gold=i,
            src=list(r.source),
            dest=list(r.dest),
            src_iou=a,
            dst_iou=b,
            rgb_mae=error,
            quality=quality,
            credit=signed,
        )
        bound[uid] = len(parts)
        parts.append(row)
    hits = len(pairs)
    missing = n - hits
    # Keep the debit before clipping. One correct photo cannot shield other errors.
    debit = (math.fsum(min(0.0, q["credit"]) for q in parts) - OMIT_COST * missing) / max(1, n)
    gain = math.fsum(max(0.0, q["credit"]) for q in parts) / max(1, n)
    value = debit + gain
    summary = dict(
        targets=n,
        predicted=m,
        paired=hits,
        missed=missing,
        extra=m - hits,
        correct=sum(r["quality"] >= 0.85 for r in parts),
        positive=sum(r["credit"] > 0 for r in parts),
        mean_error=(math.fsum(r["rgb_mae"] for r in parts if r["gold"] >= 0) / hits) if hits else None,
        debit=debit,
        gain=gain,
        reward=max(-1.0, min(1.0, value)),
        items=parts,
    )
    return summary, bound


def combine(base, picture, coverage):
    """At most 20% from image targets. False crops on editable-only pages always cost credit."""
    if not picture["targets"]:
        return base + IMAGE_WEIGHT * picture["reward"]
    assert 0.0 <= coverage <= 1.0
    contribution = max(-1.0, min(1.0, picture["debit"] + coverage * picture["gain"]))
    return min(1.0, (1.0 - IMAGE_WEIGHT) * base + IMAGE_WEIGHT * contribution)


def local_credit(item, coverage):
    x = item["credit"]
    return min(0.0, x) + max(0.0, x) * coverage


def split_locations(located, editable_count, picture):
    # locate() runs on the unmodified sampled bytes, before PNG materialization.
    spans = []
    indices = []
    marked = set()
    for lo, hi, quality, index in located:
        if index < editable_count:
            spans.append((lo, hi, quality))
            indices.append(index)
            continue
        num = index - editable_count
        assert num not in marked and 0 <= num < len(picture["items"])
        marked.add(num)
        item = picture["items"][num]
        assert item["quality"] == quality
        item.update(lo=int(lo), hi=int(hi))
    assert len(marked) == picture["predicted"]
    return spans, indices


def adjust(arr, r, adv, think):
    """Apply absolute picture feedback even when all eight candidates omit a required crop."""
    p = r.get("picture")
    if not p or not (p["targets"] or p["predicted"]):
        return
    assert r["r_compile"] and r["r_picture"] == p["reward"] and r["cut"] == think + r["forced_n"]
    # Same units and split as the learner. Unmatched editable cells are capped downstream.
    coverage = r["canonical_match"] / max(1, r["canonical_target"])
    assert 0.0 <= coverage <= 1.0
    delta = IMAGE_WEIGHT * max(-1.0, p["debit"])
    arr[:think] += 0.2 * delta
    arr[r["cut"] :] += delta
    # On an image span use only this image's signed credit, independent of easy editable labels.
    # This cannot reward a wrong box even when the rest of the response outscores its peers.
    for item in p["items"]:
        lo, hi = item["lo"], item["hi"]
        assert r["cut"] <= lo < hi < len(arr)
        arr[lo:hi] = IMAGE_WEIGHT * local_credit(item, coverage) - adv


def cap(token, r):
    for item in (r.get("picture") or {}).get("items", ()):
        if item["credit"] <= 0 or not r["canonical_match"]:
            region = token[item["lo"] : item["hi"]]
            np.minimum(region, 0.0, out=region)
