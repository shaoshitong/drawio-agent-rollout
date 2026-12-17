"""One CPU-only subprocess per batch. No CUDA context, no server and no network client."""

import os, sys, json, time, math, fcntl, multiprocessing as mp
from multiprocessing.util import Finalize
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from meanflow_io import C, SCRATCH, CACHE, SETTINGS, verified, write, dump, sha
from meanflow_d5_gold import runtime, target, verify_assets, read_rows
from meanflow_adapter import evaluate, INPUT_REJECTIONS, failure

_active = None


def init():
    global _active
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not _active
    ctx = runtime()
    _active = ctx.__enter__()
    Finalize(None, ctx.__exit__, args=(None, None, None), exitpriority=12)


@lru_cache(maxsize=4)
def gold(kind, ep):
    # Exclusive SSD cache creation only. No locks are held while scoring predictions.
    p = CACHE / ("meanflow_" + sha((kind + ":" + ep).encode()) + ".lock")
    assert p.resolve() == p
    with p.open("ab") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        return target(_active, kind, ep)


def prepare(kind, ep):
    data, path, view, mae = gold(kind, ep)
    return ep, dict(
        n=sum(c.area > 0 for c in data),
        mae=mae,
        source=view["source"],
        alignment=view["alignment"],
        canvas=view["dimensions"],
    )


def render(kind, item):
    ts = time.monotonic()
    ep = item["episode"]
    try:
        g, path, v, mae = gold(kind, ep)
        assert item["source"] in ("fixed", v["source"]) and (kind == "fixed") == (item["source"] == "fixed")
        assert v["dimensions"] == item["canvas"]
        if item["valid"]:
            assert item["stop"] == "eos"
            res = evaluate(
                _active, g, item["xml"], v["dimensions"], path, item["counts"], item["first"], item["stop"]
            )
            if res["status"] in INPUT_REJECTIONS:
                assert not res["reward"] and not res["spans"] and not res["rows"]
            else:
                assert res["status"] == "pass", res["status"]
                res.setdefault("spans", {})
                assert 0 <= res["reward"] <= 1 and abs(math.fsum(c["w"] for c in res["rows"]) - 1) < 1.0e-8
                assert res["matched"] + res["missing"] == len(res["rows"]) == sum(x.area > 0 for x in g)
                # Use stable native component identifiers. No labels or generated XML are copied to metrics.
                res.pop("boxes", None)
                res.pop("part_boxes", None)
                res.pop("labels", None)
                res["rows"] = [
                    {
                        k: c[k]
                        for k in (
                            "key",
                            "owner",
                            "kind",
                            "w",
                            "q",
                            "pred",
                            "part",
                            "f",
                            "text_paint",
                            "pred_mass",
                        )
                    }
                    for c in res["rows"]
                ]
                res["extras"] = [
                    {k: c[k] for k in ("owner", "part", "kind", "area", "cost", "text_paint")}
                    for c in res["extras"]
                ]
        else:
            assert item["status"] != "pass" and not item["xml"]
            res = failure(item["status"])
        res.update(
            gold_n=sum(c.area > 0 for c in g),
            slot=item["slot"],
            input_sha=item["input_sha"],
            episode=ep,
            elapsed=time.monotonic() - ts,
        )
        return res
    except Exception as e:
        raise RuntimeError(("V3.1 render", kind, ep, item["slot"], item["input_sha"])) from e


def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "" and Path.cwd() == C
    kind = sys.argv[1]
    out = Path(sys.argv[2])
    assert (
        kind in ("fixed", "train")
        and out.resolve() == out
        and out.is_relative_to(SCRATCH)
        and not out.exists()
    )
    db = read_rows(kind)
    head = json.loads(sys.stdin.readline())
    assert head["code"] == verified()
    ids = head["episodes"]
    n = 1280 if kind == "train" else 32
    assert len(ids) == len(set(ids)) == (256 if kind == "train" else 32) and all(e in db for e in ids)
    CACHE.mkdir(mode=0o700, exist_ok=True, parents=True)
    assert CACHE.resolve() == CACHE
    workers = SETTINGS.get("workers", 20)
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    before = time.monotonic()
    verify_assets()
    tasks = {}
    results = {}
    sources = {}
    # This Python process is separate from the distributed actor and single-threaded at fork.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn" if sys.platform == "darwin" else "fork"),
        initializer=init,
    ) as pool:
        warm = [pool.submit(prepare, kind, ep) for ep in ids]
        for line in sys.stdin:
            q = json.loads(line)
            slot = q["slot"]
            assert 0 <= slot < n and slot not in tasks
            assert ids[slot // 5 if kind == "train" else slot] == q["episode"]
            assert sha(dump(q["xml"]).encode()) == q["input_sha"]
            tasks[slot] = pool.submit(render, kind, q)
        assert set(tasks) == set(range(n))
        for f in as_completed(warm):
            e, ref = f.result()
            assert e not in sources and ref["n"] > 0
            sources[e] = ref
        for f in as_completed(tasks.values()):
            r = f.result()
            assert tasks[r["slot"]] == f and r["gold_n"] == sources[r["episode"]]["n"]
            results[r["slot"]] = r
    assert len(sources) == len(ids) and len(results) == n
    write(
        out,
        dump(
            dict(
                answers=[results[k] for k in range(n)],
                targets=sources,
                code=head["code"],
                kind=kind,
                seconds=time.monotonic() - before,
            )
        ),
    )
    print("V31_RENDER_PASS", kind, n, round(time.monotonic() - before, 3), flush=True)


if __name__ == "__main__":
    main()
