"""Overlap complete GDPO groups with generation without splitting groups across revisions."""

from collections import deque
import math
import meanflow_core_v10 as core


def failure_cost(r):
    # Apply the difference from an ordinary compile failure exactly once.
    # global_reward already contains this cost; GDPO only reads the five r_* fields.
    kind = r["stop_reason"]
    assert kind in {"length", "abort", "eos"}
    budget = 0.25 if kind == "length" else 0.0
    assert r["budget_penalty"] == budget
    assert abs(r["global_reward"] - (r["critic_reward"] - budget)) < 1e-7
    if kind == "abort":
        assert r["stop_detail"] in (
            "xml_coord_drift_oob",
            "xml_repeat_sig_streak",
            "xml_overlong_line",
            "xml_document_repeat",
        )
        assert abs(r["critic_reward"] + 1.5) < 1e-7 and r["r_compile"] == 0.0
        return 0.5
    return budget


def effective(ordered, G):
    adv, stats = core.compute_conditional_gdpo_advantages(ordered, G)
    for i, r in enumerate(ordered):
        cost = failure_cost(r)
        if cost:
            assert r["r_compile"] == 0.0 and adv[i] < 1e-6
            adv[i] = max(-5.0, adv[i] - cost)
            assert adv[i] < 0
    stats["critic_reward"] = sum(r["critic_reward"] for r in ordered) / len(ordered)
    stats["budget_penalty"] = sum(r["budget_penalty"] for r in ordered) / len(ordered)
    stats["budget_advantages"] = [[r["slot"], adv[i]] for i, r in enumerate(ordered) if r["budget_penalty"]]
    stats["loop_advantages"] = [
        [r["slot"], adv[i]] for i, r in enumerate(ordered) if r["stop_reason"] == "abort"
    ]
    stats["loop_penalty"] = 0.5 * len(stats["loop_advantages"]) / len(ordered)
    stats["no_signal_groups"] = sum(
        max(abs(x) for x in adv[i : i + G]) < 1.0e-7 for i in range(0, len(adv), G)
    )
    return adv, stats


def pipeline(arrivals, dp):
    """A group's centered raw scores sum to zero. Accumulate the *unscaled*
    gradient only if the minimum possible batch sigma proves clipping impossible.
    All remaining scores use the exact final clipped advantage times the shared
    denominator. Normalize once before clipping gradients and the optimizer step.
    """
    N, G = 1280, 5
    assert N % G == 0 and type(dp) is int and 0 < dp <= N
    groups = [[] for _ in range(N // G)]
    ready = [deque() for _ in range(dp)]
    deferred = {}
    scheduled = {}
    all_items = {}
    sumsq = 0.0
    sent = 0
    for value in arrivals:
        if isinstance(value, BaseException):
            raise value
        if isinstance(value, float):
            roll_s = value
            break
        slot = value["slot"]
        g = value["group_idx"]
        assert 0 <= slot < N and slot // G == g and slot not in all_items
        all_items[slot] = value
        groups[g].append(value)
        if len(groups[g]) != G:
            continue
        group = sorted(groups[g], key=lambda x: x["slot"])
        _, local = core.compute_conditional_gdpo_advantages(group, G)
        raw = local["raw_adv"]
        assert abs(sum(raw)) < 1.0e-7
        sumsq += sum(v * v for v in raw)
        for item, score in zip(group, raw, strict=True):
            deferred[item["slot"]] = float(score)
        lower = math.sqrt(max(0.0, sumsq / N - 1.0e-14))
        if lower > 1.0e-5:
            for i, a in list(deferred.items()):
                if not failure_cost(all_items[i]) and abs(a) + 1.0e-7 < 5.0 * lower:
                    ready[i % dp].append(i)
                    scheduled[i] = deferred.pop(i)
        # Hold the last microbatch until all advantages have been cross-checked.
        while all(ready) and sent < N - dp and len(all_items) < N:
            ids = [q.popleft() for q in ready]
            sent += dp
            yield [(all_items[i], scheduled[i]) for i in ids], None
    assert set(all_items) == set(range(N))
    ordered = [all_items[i] for i in range(N)]
    adv, stats = effective(ordered, G)
    std = stats["adv_std"]
    denominator = std + 1e-6 if std > 1e-5 else 1.0
    assert abs(stats.pop("adv_mean")) < 1e-7
    stats.pop("raw_adv")
    for i in sorted(deferred):
        scheduled[i] = adv[i] * denominator
        ready[i % dp].append(i)
    error = max(abs(scheduled[i] / denominator - adv[i]) for i in range(N))
    if error > 1e-6:
        raise ValueError(("advantage mismatch", error))
    stats.update(
        rollout_s=roll_s,
        advantage_error=error,
        denominator=denominator,
        early_samples=sent,
        normal_eos=sum(r["stop_reason"] == "eos" for r in ordered),
        ir_loop=sum(r["stop_reason"] == "abort" for r in ordered),
        think_repeat_closed=sum(r["think_repeat_closed"] for r in ordered),
        length_stops=sum(r["stop_reason"] == "length" for r in ordered),
        max_completion=max(r["completion_tokens"] for r in ordered),
    )
    assert stats["normal_eos"] + stats["ir_loop"] + stats["length_stops"] == N
    # Each full round drained exactly one row per owner. Only the lowest
    # N%dp owners have a remaining row. No padded entry ever enters the stream.
    while sent < N:
        width = min(dp, N - sent)
        assert all(bool(q) == (owner < width) for owner, q in enumerate(ready))
        ids = [ready[j].popleft() for j in range(width)]
        assert all(slot % dp == j for j, slot in enumerate(ids))
        sent += width
        yield [(all_items[i], scheduled[i]) for i in ids], (stats if sent == N else None)
    assert sent == N and not any(ready)
