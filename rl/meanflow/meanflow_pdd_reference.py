"""Training-only costs in post-GDPO units, with an immutable per-image reference."""

import hashlib, json, math
from functools import lru_cache
from pathlib import Path
from meanflow_score_config import checked_root, digest, load_config

CREDIT = {"v31_c6": (0.6, 0.0, 0.75, True)}
MEASUREMENT_SHA = digest(Path(__file__).with_name("meanflow_pdd_measure.py"))


@lru_cache(maxsize=1)
def _reference():
    path = checked_root() / "meanflow_lengths.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != load_config()["train"]["lengths_sha256"]:
        raise ValueError("Untrusted reference lengths")
    table = json.loads(data)
    assert table["measurement_sha"] == MEASUREMENT_SHA
    assert table["train_sha256"] == load_config()["score"]["train_sha256"]
    return table["lengths"], table["table_sha"]


WEIGHT = 0.50
THOUGHT_WEIGHT = 0.20
THOUGHT_WINDOW = 8192
THOUGHT_SLOPE = 0.75
RELATIVE_WEIGHT = 0.50
NORMAL_CLOSE = 248069
FIELDS = (
    "gold_tokens",
    "thought_budget",
    "body_content",
    "thought_content",
    "body_excess",
    "thought_excess",
    "body_cost",
    "thought_cost",
    "body_start",
    "net_cost",
    "thought_linear",
    "thought_relative",
    "thought_peer",
    "thought_saved",
    "thought_range",
)
_table = None


def policy():
    import meanflow_markup63 as fmt
    from drawio.compare import meanflow_picture as pictures

    return dict(
        editable_only=False,
        pictures=pictures.policy(),
        system_prompt_sha=fmt.SYSTEM_SHA,
        unmatched_advantage="nonpositive before body excess",
        parent="combined",
        extra_weight=0.0,
        coverage_target="presence",
        header_credit=None,
        length_target="gold_xml",
        length_weight=WEIGHT,
        thought_weight=1.0,
        thought_window=THOUGHT_WINDOW,
        thought_relative_weight=RELATIVE_WEIGHT,
        thought_cost="linear excess plus quality-constrained relative cost over sampled thought",
        thought_peer="shortest valid same-prompt peer no worse on match, quality sum, strict, extras, global reward and picture reward",
        thought_relative="min(excess, saved) / max(8192, valid group range)",
        thought_scale=THOUGHT_WEIGHT,
        reference_sha=_reference()[1],
        measurement_sha=MEASUREMENT_SHA,
        body_budget="editable V1 XML tokens",
        thought_budget="min(4096,max(1024,ceil(gold/4)))",
        units="post-GDPO, before per-trajectory normalization",
        function="body only: weight * max(0,1-budget/length), excess sampled positions only",
        exclusions=["prompt", "forced", "thought close", "EOS"],
        stops=["eos", "abort", "length"],
    )


def bind(pool):
    global _table
    LENGTHS, TABLE_SHA = _reference()
    assert len(pool) >= len(LENGTHS) == 5344
    data = [(r["episode_id"], r["gold_sha"], b) for r, b in zip(pool[:5344], LENGTHS, strict=True)]
    assert hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest() == TABLE_SHA
    lookup = {(e, h): b for e, h, b in data}
    assert len(lookup) == 5344 and all(isinstance(b, int) and b > 0 for b in lookup.values())
    assert all((r["episode_id"], r["gold_sha"]) in lookup for r in pool)
    if _table is not None:
        assert _table == lookup
    _table = lookup
    return lookup


def allowance(gold):
    return min(4096, max(1024, (gold + 3) // 4))


def excess(n, reference):
    if n <= reference:
        return 0, 0.0
    return n - reference, WEIGHT * ((n - reference) / n)


def annotate(r, gold):
    assert isinstance(gold, int) and gold > 0
    t = r["sampled_think"]
    forced = r["forced_n"]
    ids = r["ids"]
    n = r["completion_tokens"]
    eos = int(r["stop_reason"] == "eos")
    assert 0 <= t <= n and len(ids) == n + forced
    # When the close was inserted, t counts only sampled reasoning. If there is
    # no close, a final EOS belongs to neither segment.
    closed = bool(forced or (t and int(ids[t - 1]) == NORMAL_CLOSE))
    if forced:
        assert t == r["first_n"] and NORMAL_CLOSE in ids[t : t + forced]
    if not closed:
        assert t == n and not r["r_compile"]
    thought = t - int(closed and not forced) - int(not closed and eos)
    body = n - t - eos if closed else 0
    start = t + forced
    if r["r_compile"]:
        assert start == r["cut"] and eos
    assert min(thought, body) >= 0 and max(thought, start + body if body else 0) <= len(ids) - eos
    ref = allowance(gold)
    nb, cb = excess(body, gold)
    nt = max(0, thought - ref)
    linear = min(1.0, THOUGHT_SLOPE * nt / THOUGHT_WINDOW)
    r.update(
        gold_tokens=gold,
        thought_budget=ref,
        body_start=start,
        body_content=body,
        thought_content=thought,
        body_excess=nb,
        thought_excess=nt,
        body_cost=cb,
        thought_linear=linear,
    )
    apply_peer(r, None, 0)


def apply_peer(r, peer, spread):
    saved = r["thought_content"] - peer["thought_content"] if peer is not None else 0
    assert 0 <= saved <= spread and (peer is None or saved > 0)
    # Only excess time is chargeable. The floor keeps a one-token gap from
    # receiving a large relative cost when the group is nearly tied.
    relative = RELATIVE_WEIGHT * min(r["thought_excess"], saved) / max(THOUGHT_WINDOW, spread)
    cost = r["thought_linear"] + relative
    t = r["sampled_think"]
    mass = THOUGHT_WEIGHT * t + (r["completion_tokens"] - t)
    assert mass > 0 and 0 <= relative <= RELATIVE_WEIGHT and 0 <= cost <= 1.0 + RELATIVE_WEIGHT
    net = (r["body_excess"] * r["body_cost"] + THOUGHT_WEIGHT * r["thought_content"] * cost) / mass
    assert 0 <= net <= 1.0 + RELATIVE_WEIGHT + 1.0e-12
    r.update(
        thought_cost=cost,
        thought_relative=relative,
        thought_peer=peer["slot"] if peer is not None else -1,
        thought_saved=saved,
        thought_range=spread,
        net_cost=net,
    )


def compare(group):
    assert (
        len(group) == 5
        and len({(q["episode_id"], q["canonical_gold"], q["group_idx"], q["thought_budget"]) for q in group})
        == 1
    )
    assert len({q["slot"] for q in group}) == 5
    valid = sorted((q for q in group if q["r_compile"]), key=lambda q: (q["thought_content"], q["slot"]))
    if len(valid) < 2:
        return
    spread = valid[-1]["thought_content"] - valid[0]["thought_content"]
    if not spread or not any(q["thought_excess"] for q in valid):
        return
    quality = {
        q["slot"]: (
            q["canonical_match"],
            math.fsum(obj[2] for obj in q["object_spans"]),
            q["canonical_strict"],
            q["canonical_match"] - q["canonical_pred"],
            q["global_reward"],
            q.get("r_picture", 0.0),
        )
        for q in valid
    }
    assert all(math.isfinite(v) for score in quality.values() for v in score)
    for r in valid:
        if not r["thought_excess"]:
            continue
        chosen = None
        for peer in valid:
            if peer["thought_content"] >= r["thought_content"]:
                break
            if all(a >= b for a, b in zip(quality[peer["slot"]], quality[r["slot"]])):
                chosen = peer
                break
        apply_peer(r, chosen, spread)


def assign(group):
    assert _table is not None
    for r in group:
        annotate(r, _table[r["episode_id"], r["canonical_gold"]])
    compare(group)


def adjust(arr, r):
    # The two spans are disjoint. No advantage is added for writing less.
    if r["body_excess"]:
        end = r["body_start"] + r["body_content"]
        arr[end - r["body_excess"] : end] -= r["body_cost"]
    if r["thought_excess"]:
        # One trajectory cost, once, on all sampled reasoning content.
        # Close tokens, forced tokens, EOS and the XML receive none of it.
        arr[: r["thought_content"]] -= THOUGHT_WEIGHT * r["thought_cost"]


def metrics(rows):
    assert len(rows) == 1280 and all(t["length_target"] == "gold_xml" for t in rows)
    x = {
        k: math.fsum(t[k] for t in rows) / len(rows)
        for k in FIELDS
        if k not in ("body_start", "thought_peer")
    }
    x.update(
        n_relative=sum(t["thought_peer"] >= 0 for t in rows),
        n_saturated=sum(t["thought_linear"] == 1.0 for t in rows),
        n_body=sum(t["body_excess"] > 0 for t in rows),
        n_thought=sum(t["thought_excess"] > 0 for t in rows),
        n_both=sum(t["body_excess"] > 0 and t["thought_excess"] > 0 for t in rows),
        n_invalid=sum(not t["r_compile"] and t["net_cost"] > 0 for t in rows),
        n_gold_beyond_limit=sum(t["gold_tokens"] >= 98304 for t in rows),
    )
    return x


def rates(profile, initial):
    assert profile == "v31_c6" and initial == 1e-6
    return [[21, 1000, initial]]


def rate_at(schedule, step):
    # Step zero represents the optimizer before the first update.
    assert isinstance(step, int) and 0 <= step <= 1000
    if schedule == [[21, 1000, 1e-06]] and step <= 20:
        return 2e-6 if step <= 10 else 1e-6
    (rate,) = [lr for first, last, lr in schedule if first <= max(1, step) <= last]
    return rate


def configure_update(opt, schedule, step):
    # Call after the previous optimizer snapshot has been serialized. Do not
    # replace Adam, reset moments, reset the sample cursor or touch the queue.
    assert opt.local_writer is None and opt.param_groups is opt.inner.param_groups
    prior = rate_at(schedule, step - 1)
    current = rate_at(schedule, step)
    assert opt.param_groups and all(g["lr"] == prior for g in opt.param_groups)
    if current != prior:
        for group in opt.param_groups:
            group["lr"] = current
    assert all(g["lr"] == current for g in opt.inner.param_groups)
    return opt.inner.param_groups[0]["lr"]
