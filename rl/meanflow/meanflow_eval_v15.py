"""Fixed held-out paired evaluation on the exact deployed policy version."""

import json, time, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from meanflow_batch_v11 import URL, write_json
import meanflow_core_v10 as core

ROOT = Path(__file__).parent
from meanflow_runtime import score_path, episode, digest, load_config

DB = score_path("fixed_file")
IMAGES = score_path("fixed_images")


def run(folder, proc, eid, version):
    def check_version():
        from meanflow_transport import version as current_version

        assert current_version(URL, timeout=30) == version

    check_version()
    assert digest(DB) == load_config()["score"]["fixed_sha256"]
    rows = [json.loads(x) for x in DB.read_bytes().splitlines() if x.strip()]
    assert len(rows) == len(set(episode(r) for r in rows)) == 32
    assert all((IMAGES / (r["episode_id"] + ".png")).is_file() for r in rows)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(
        folder / "inputs.json",
        dict(
            version=version,
            temperature=0.6,
            top_p=0.95,
            seed=91362,
            concurrency=32,
            dataset_sha=hashlib.sha256(DB.read_bytes()).hexdigest(),
            max_new_tokens=131072,
            thinking=True,
            examples=[
                [
                    r["episode_id"],
                    hashlib.sha256((IMAGES / (r["episode_id"] + ".png")).read_bytes()).hexdigest(),
                ]
                for r in rows
            ],
        ),
    )

    def one(i, row):
        assert Path(core.resolve_image_path(row)) == IMAGES / (row["episode_id"] + ".png")
        core._sampling.seed = 91362 + 2 * i
        core._sampling.policy = version
        a = core.rollout_one(row, i, proc, eid, URL, 139264, 131072, 0.6, 0.95)
        assert a["stop_reason"] in ("abort", "eos", "length") and a["completion_tokens"] > 0
        text = a.pop("completion_text").removesuffix("<|im_end|>")
        a.pop("prompt_text")
        raw = text.partition("</think>")[2]
        if a["forced_n"]:
            if not raw.startswith("\n"):
                raise ValueError("system suffix missing")
            raw = raw[1:]
        a["answer"] = raw
        a["has_think_close"] = "</think>" in text
        a["idx"] = i
        a["version"] = version
        return a

    import meanflow_d5_online as d5

    window = d5.Window("fixed", rows)
    start = time.monotonic()
    with ThreadPoolExecutor(32) as pool:
        futures = [pool.submit(one, i, r) for i, r in enumerate(rows)]
        items = []
        for f in as_completed(futures):
            a = f.result()
            window.push(a)
            items.append(a)
    v2summary = d5.fixed(rows, items, window)
    for a in items:
        write_json(folder / ("case-%02d.json" % a["idx"]), a)
    check_version()
    assert sorted(x["idx"] for x in items) == list(range(32))
    stats = {
        k: sum(x[k] for x in items) / 32
        for k in [
            "r_compile",
            "r_recall",
            "r_box",
            "r_style",
            "r_label",
            "global_reward",
            "completion_tokens",
            "think_content",
            "body_content",
        ]
    }
    stats.update(
        version=version,
        seconds=time.monotonic() - start,
        n=32,
        compiled=sum(x["r_compile"] > 0.5 for x in items),
        think_closed=sum(x["think_repeat_closed"] for x in items),
        **{s: sum(x["stop_reason"] == s for x in items) for s in ["eos", "abort", "length"]},
    )
    stats.update(v2summary)
    write_json(folder / "summary.json", stats)
    print("EVALUATED", json.dumps(stats), flush=True)
