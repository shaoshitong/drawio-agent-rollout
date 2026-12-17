"""Wire native V3.1 results to the real actor loss. All rendering stays off the GPU actors."""

import os, time, json, hashlib, subprocess, tempfile, math
from pathlib import Path
import numpy as np
from meanflow_io import C, CPU_PYTHON, SCRATCH, verified, sha, dump
from meanflow_score_config import config_path, repo_root
import meanflow_adapter as v3
import meanflow_component as component

LAMBDA = 0.6
PROFILE = "v31_c6"
assert component.PROFILES[PROFILE] == (LAMBDA, 0.0, 0.75, True)
assert v3.VERSION == "V3.1"


def digest_ids(r):
    # These fields exist before push. Body boundaries are derived later from the same IDs.
    shape = tuple(int(r[k]) for k in ("cut", "first_n", "forced_n", "completion_tokens", "group_idx", "slot"))
    if len(r["ids"]) != shape[2] + shape[3]:
        raise ValueError("sample length changed")
    if "body_start" in r:
        t = component.think_count(r)
        if t != r["sampled_think"] or t + r["forced_n"] != r["body_start"]:
            raise ValueError("sample boundary changed")
    return (
        hashlib.sha256(memoryview(r["ids"]).cast("B")).hexdigest(),
        shape,
        r["stop_reason"],
        r["canonical_status"],
        bool(r["r_compile"]),
        r["canonical_gold"],
    )


class Window:
    """Stream finished actions in generation order. The learner rejoins only by immutable slot."""

    def __init__(self, kind, rows):
        self.kind = kind
        self.rows = rows
        self.code = verified()
        self.episodes = [r["episode_id"] for r in rows]
        self.seen = {}
        self.ids = {}
        self.tokenizer = None
        self.n = 1280 if kind == "train" else 32
        assert kind in ("train", "fixed") and len(self.episodes) == len(set(self.episodes)) == (
            256 if kind == "train" else 32
        )
        assert os.environ.get("RANK", "0") == "0"
        SCRATCH.mkdir(mode=0o700, parents=True, exist_ok=True)
        assert SCRATCH.resolve() == SCRATCH
        self.dir = Path(tempfile.mkdtemp(prefix="meanflow_score_", dir=SCRATCH))
        self.log = self.dir / "meanflow_render.log"
        self.out = self.dir / "meanflow_scores.json"
        self.started = time.monotonic()
        # No TP or distributed credentials, devices or library paths enter the editor process.
        env = {k: os.environ[k] for k in ("HOME", "PATH", "USER", "LANG", "LC_ALL", "TZ") if k in os.environ}
        env.update(
            CUDA_VISIBLE_DEVICES="",
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        env.update(MEANFLOW_CONFIG=str(config_path()), PYTHONPATH=str(repo_root()))
        with self.log.open("xb") as log:
            self.proc = subprocess.Popen(
                [str(CPU_PYTHON), "-B", "-u", str(C / "meanflow_d5_cpu.py"), kind, str(self.out)],
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=log,
                cwd=C,
                env=env,
            )
        self.send(dict(episodes=self.episodes, code=self.code))

    def last_error(self):
        return ("V3.1 CPU scoring failed", self.kind, self.proc.poll())

    def send(self, value):
        try:
            self.proc.stdin.write((dump(value) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError(self.last_error()) from exc

    def push(self, rec, tokenizer=None):
        train = self.kind == "train"
        slot = rec["slot"] if train else rec["idx"]
        row = self.rows[slot // 5 if train else slot]
        assert slot not in self.seen and 0 <= slot < self.n and row["episode_id"] == rec["episode_id"]
        valid = bool(rec["r_compile"])
        status = (
            "pass"
            if valid
            else rec.get("canonical_status")
            or ("uncompiled" if rec["stop_reason"] == "eos" else rec["stop_reason"])
        )
        assert valid == (status == "pass")
        first = 0
        counts = None
        xml = ""
        if train:
            assert slot // 5 == rec["group_idx"] and rec["canonical_gold"] == row["gold_sha"]
            self.ids[slot] = digest_ids(rec)
            if valid and tokenizer is None:
                raise ValueError("missing tokenizer on a compiled action")
            if tokenizer is not None:
                self.tokenizer = tokenizer
            if valid:
                first = rec["cut"]
                assert 0 < first < len(rec["ids"]) - 1 and rec["stop_reason"] == "eos"
                xml = tokenizer.decode(
                    rec["ids"][first:-1].tolist(),
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                counts = v3.sampled_bytes(rec["ids"], tokenizer, first, xml)
                assert len(counts) == len(rec["ids"]) - first - 1
        elif valid:
            xml = rec["answer"]
        if not valid and rec["stop_reason"] == "eos" and (status == "ParseError" or not train):
            # Reconsider only a complete code fence accepted by the existing
            # native validator. Leave r_compile, status, cut and all actions intact.
            text = None
            if train and tokenizer is not None:
                ids = rec["ids"]
                if rec["forced_n"]:
                    start = rec["first_n"] + rec["forced_n"]
                    if v3._decode(tokenizer, ids[rec["first_n"] : start]) != "\n</think>\n":
                        raise ValueError("system span mismatch")
                else:
                    pos = np.flatnonzero(ids == 248069)
                    start = int(pos[0]) + 1 if len(pos) else len(ids)
                if start < len(ids) - 1:
                    text = v3._decode(tokenizer, ids[start:-1])
            elif not train:
                text = rec.get("answer")
            view = v3.envelope(text) if text else None
            if view and v3.checked_native(view["text"], tuple(row["canvas"]))[2] == "pass":
                xml = text
                if train:
                    first = start
                    counts = v3.sampled_bytes(ids, tokenizer, start, xml)
                valid = True
        d = sha(dump(xml).encode())
        self.send(
            dict(
                slot=slot,
                episode=rec["episode_id"],
                source=row["gold_sha"] if train else "fixed",
                canvas=list(map(int, row["canvas"])),
                first=first,
                counts=counts,
                stop=rec["stop_reason"],
                valid=valid,
                status=status,
                xml=xml,
                input_sha=d,
            )
        )
        self.seen[slot] = d
        if len(self.seen) == self.n:
            self.proc.stdin.close()

    def collect(self, ordered):
        t0 = time.monotonic()
        assert len(ordered) == self.n and set(self.seen) == set(range(self.n))
        ret = self.proc.wait()
        if ret or not self.out.is_file():
            raise RuntimeError(self.last_error())
        q = json.loads(self.out.read_bytes())
        out = q["answers"]
        assert len(out) == self.n and q["kind"] == self.kind and q["code"] == self.code
        for slot, (rec, r) in enumerate(zip(ordered, out, strict=True)):
            assert rec.get("slot", rec.get("idx")) == r["slot"] == slot
            assert (
                rec["episode_id"] == r["episode"]
                and self.seen[slot] == r["input_sha"]
                and r["version"] == "V3.1"
            )
            assert math.isfinite(r["reward"]) and 0 <= r["reward"] <= 1
            if r["status"] in v3.INPUT_REJECTIONS:
                assert r["reward"] == 0.0 and not r["spans"] and not r["rows"] and not r["extras"]
            else:
                if r.get("wrapped"):
                    assert not rec["r_compile"] and rec["stop_reason"] == "eos" and r["status"] == "pass"
                else:
                    assert bool(rec["r_compile"]) == (r["status"] == "pass")
            if self.kind == "train":
                assert (
                    self.ids[slot] == digest_ids(rec)
                    and rec["canonical_gold"] == q["targets"][r["episode"]]["source"]
                )
        duration = [x["elapsed"] for x in out]
        stats = dict(
            wall_s=time.monotonic() - self.started,
            worker_s=q["seconds"],
            blocking_s=time.monotonic() - t0,
            p50_s=float(np.median(duration)),
            p95_s=float(np.quantile(duration, 0.95)),
            layers_mae=max(
                [x["mae"] for x in q["targets"].values()] + [x.get("layer_mae", 0.0) for x in out]
            ),
            scores_sha=sha(self.out.read_bytes()),
        )
        assert stats["layers_mae"] <= 0.65
        return out, stats


def plan(records, window):
    rows = sorted(records, key=lambda r: r["slot"])
    assert len(rows) == 1280 and all(
        r["slot"] == i and r["group_idx"] == i // 5 and r["coverage_delta"] == 0.0 for i, r in enumerate(rows)
    )
    results, stats = window.collect(rows)
    for start in range(0, 1280, 5):
        g = results[start : start + 5]
        group = rows[start : start + 5]
        assert len({(q["episode_id"], q["group_idx"], q["canonical_gold"]) for q in group}) == 1
        credits = v3.group(g, lam=LAMBDA, renorm=True)
        assert abs(sum(c["global_z"] for c in credits)) < 1.0e-6
        for rec, res, c in zip(group, g, credits, strict=True):
            # Keep the source data and saved actions immutable. No V1 correction reaches the head.
            assert not any(rec["component_delta"]) and rec["length_target"] == "gold_xml"
            if c["all_invalid"]:
                v3.bind_rejection(
                    rec, res, window.tokenizer, window.rows[start // 5]["canvas"], res["gold_n"]
                )
            rec["d5_result"] = res
            rec["d5_credit"] = dict(global_z=c["global_z"], cells=c["cells"], all_invalid=c["all_invalid"])
            assert rec["slot"] == res["slot"]
            if rec["r_compile"]:
                assert rec["body_start"] == rec["cut"]
    return stats


def staged(rec):
    return v3.stages(rec, rec["d5_result"], rec["d5_credit"])


def apply(sample, rec, scale):
    # Overwrite (don't accumulate) after prepare and before the policy head.
    return v3.apply(sample, staged(rec), scale)


def summary(res):
    rows = res["rows"]
    missing = res["gold_n"] - res["matched"]
    assert missing >= 0
    return dict(
        G=res["reward"],
        status=res["status"],
        valid=res["status"] == "pass",
        gold=res["gold_n"],
        matched=res["matched"],
        missing=missing,
        extra=res["extra"],
        strict=sum(x["q"] >= 0.85 for x in rows),
        sum_q=math.fsum(x["q"] for x in rows),
        base=res.get("base", 0.0),
        extra_cost=res.get("extra_cost", 0.0),
        layer_mae=res.get("layer_mae"),
        input_sha=res["input_sha"],
        wrapped=bool(res.get("wrapped")),
        format_spans=res.get("format_spans", []),
        shared_markers=res.get("shared_markers", 0),
        body_bytes=res.get("body_bytes"),
    )


def feedback(x, r, old):
    res = r["d5_result"]
    c = r["d5_credit"]
    z = c["global_z"]
    s = staged(r)
    raw = np.full(len(s["mask"]), z)
    raw[: r["sampled_think"]] *= 0.2
    raw *= s["mask"]
    delta = s["adjusted"] - raw
    tail = v3.tail_cost(r["thought_excess"])
    x.update(
        legacy_global_reward=x["global_reward"],
        legacy_critic_reward=x["critic_reward"],
        legacy_advantage=old,
        advantage=z,
        global_reward=res["reward"],
        critic_reward=res["reward"],
        reward_version="V3.1",
        v3=summary(res),
        thought_tail_cost=tail,
        net_cost=float(s["cost"].sum() / r["weighted_length"]),
        legacy_net_cost=x["net_cost"],
        lambda_v3=LAMBDA,
    )
    assert (
        abs(x["net_cost"] - x["legacy_net_cost"] - 0.2 * tail * r["thought_excess"] / r["weighted_length"])
        < 1.0e-9
    )
    # q, weights, native owner and local update are in V3.1. Preserve V1 diagnostics in separate keys.
    x["v3"]["strict_format"] = bool(r["r_compile"])
    x["v3"].update(
        surplus=[[q["owner"], q["part"], q["kind"], q["area"]] for q in res["extras"]],
        spans=res["spans"],
        cells=c["cells"],
        targets=[[q["key"], q["w"], q["q"], q["pred"], q["kind"]] for q in res["rows"]],
    )
    x["v3"].update(
        residual=res.get("residual", 0.0),
        prediction_masses=[q["pred_mass"] for q in res["rows"]],
        extra_costs=[q["cost"] for q in res["extras"]],
        target_digest=res.get("target_digest"),
        text_spans=res.get("text_spans", {}),
        glyph_spans=res.get("glyph_spans", {}),
        rejected_spans=res.get("rejected_spans", []),
        all_invalid=c["all_invalid"],
        anchors=res.get("anchors", []),
        body_nonzero_tokens=int(
            np.count_nonzero(s["final"][r["body_start"] : r["body_start"] + r["body_content"]])
        ),
        thought_cost_tokens=int(np.count_nonzero(s["cost"][: r["body_start"]])),
        targeted_tokens=sum(b - a for a, b, k in res.get("rejected_spans", [])),
    )
    for k in (
        "object_spans",
        "gold_index",
        "canonical_match",
        "canonical_pred",
        "canonical_target",
        "canonical_strict",
    ):
        x["legacy_" + k] = x[k]
    x["canonical_target"] = res["gold_n"]
    x["canonical_strict"] = x["v3"]["strict"]
    x["canonical_match"] = res["matched"]
    x["canonical_pred"] = res["matched"] + res["extra"]
    by_owner = {}
    for j, q in enumerate(res["rows"]):
        if q["pred"] is not None:
            by_owner.setdefault(q["pred"], []).append((j, q["w"], q["q"]))
    x["object_spans"] = []
    x["gold_index"] = []
    x["component_delta"] = []
    for name, (a, b) in sorted(res["spans"].items(), key=lambda p: p[1][0]):
        hits = by_owner.get(name, [])
        q = math.fsum(w * q for _, w, q in hits) / math.fsum(w for _, w, _ in hits) if hits else 0.0
        x["object_spans"].append([a, b, q])
        x["gold_index"].append(hits[0][0] if len(hits) == 1 else (-2 if hits else -1))
        x["component_delta"].append(c["cells"][name]["adv"] - z)
    return delta, z


def combine(samples):
    vv = [q["v3"] for q in samples]
    n = len(vv)
    gold = sum(q["gold"] for q in vv)
    match = sum(q["matched"] for q in vv)
    assert n in (32, 1280) and gold > 0
    out = {k: sum(q[k] for q in vv) for k in ("gold", "matched", "missing", "extra", "strict", "valid")}
    out.update(
        G=math.fsum(q["G"] for q in vv) / n,
        matched_q=math.fsum(q["sum_q"] for q in vv) / match if match else None,
        q_with_missing=math.fsum(q["sum_q"] for q in vv) / gold,
    )
    return out


def metrics(row, samples, stats):
    assert len(samples) == 1280 and row["object_strength"] == LAMBDA and row["coverage_n"] == 0
    row["v3"] = combine(samples)
    row["v3_render"] = stats
    legacy = (
        "global_reward",
        "critic_reward",
        "adv_std",
        "advantage_error",
        "no_signal_groups",
        "budget_advantages",
        "loop_advantages",
    )
    row["v1_diagnostics"] = {k: row[k] for k in legacy}
    row["global_reward"] = row["critic_reward"] = row["v3"]["G"]
    row["adv_std"] = float(np.std([x["advantage"] for x in samples]))
    row["no_signal_groups"] = sum(
        all(abs(x["advantage"]) < 1.0e-9 for x in samples[j : j + 5]) for j in range(0, 1280, 5)
    )
    row["v3"]["rejected_tokens"] = sum(x["v3"]["targeted_tokens"] for x in samples)
    row["v3"]["global_zero_groups"] = row["no_signal_groups"]
    row["v3"]["body_zero_groups"] = sum(
        all(x["v3"]["body_nonzero_tokens"] == 0 for x in samples[j : j + 5]) for j in range(0, 1280, 5)
    )
    row["v3"]["body_targeted_tokens"] = row["v3"]["rejected_tokens"]
    row["v3"]["thought_cost_tokens"] = sum(x["v3"]["thought_cost_tokens"] for x in samples)
    row["v3"]["all_invalid_groups"] = sum(samples[j]["v3"]["all_invalid"] for j in range(0, 1280, 5))
    row["budget_advantages"] = [
        [x["slot"], x["advantage"] - 0.25] for x in samples if x["stop_reason"] == "length"
    ]
    row["loop_advantages"] = [
        [x["slot"], x["advantage"] - 0.5] for x in samples if x["stop_reason"] == "abort"
    ]
    row["reference"]["thought_tail_cost"] = math.fsum(x["thought_tail_cost"] for x in samples) / 1280
    row["reference"]["tail_active"] = sum(x["thought_tail_cost"] > 0 for x in samples)


def fixed(rows, items, window):
    ordered = sorted(items, key=lambda x: x["idx"])
    results, stats = window.collect(ordered)
    for x, r in zip(ordered, results, strict=True):
        x["v3"] = summary(r)
        x["v3"]["strict_format"] = bool(x["r_compile"])
        x["legacy_global_reward"] = x["global_reward"]
        x["global_reward"] = r["reward"]
        x["reward_version"] = "V3.1"
    return dict(
        v3=combine(ordered),
        v3_render=stats,
        reward_version="V3.1",
        legacy_global_reward=math.fsum(x["legacy_global_reward"] for x in ordered) / 32,
    )
