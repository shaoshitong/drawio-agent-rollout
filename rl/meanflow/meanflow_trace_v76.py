"""Keep the exact sampled action ids, nucleus and selected log probability."""

from meanflow_boundary_v35 import END_ID, check_end, event, stage_view
import uuid, math
import numpy as np

try:
    import orjson as json
except ImportError:
    import json
STREAM = 48
LIMIT = 96 * 1024
VOCAB = 248320
from meanflow_transport import generate, version as version


def stream(
    core,
    tokenizer,
    raw_prompt,
    image,
    budget,
    temp,
    top_p,
    canvas,
    stage,
    seed,
    url,
    policy,
    check_distribution=False,
):
    assert 1 <= budget <= 131072 and stage in (1, 2) and temp == 1.0 and top_p == 0.95
    rid = "meanflow_" + uuid.uuid4().hex
    payload = {
        "input_ids": raw_prompt,
        "image_data": image,
        "rid": rid,
        "stream": True,
        "return_prompt_token_ids": check_distribution or stage == 2,
        "return_sampling_mask": True,
        "sampling_logprobs_mode": "support" if check_distribution else "selected",
        "sampling_params": {
            "max_new_tokens": budget,
            "temperature": temp,
            "top_p": top_p,
            "top_k": VOCAB,
            "skip_special_tokens": False,
            "sampling_seed": int(seed),
            "no_stop_trim": True,
            "stream_interval": STREAM,
        },
    }
    ids = []
    nucleus = []
    mu = []
    chunks = []
    chars = 0
    last = 0
    stop = None
    reason = ""
    prefill = None
    closed = False
    with generate(url, payload, (20, 600)) as resp:
        if not resp.ok:
            raise ValueError(("generate", resp.status_code))
        for line in resp.iter_lines(chunk_size=32768):
            if not line:
                continue
            if not line.startswith(b"data:"):
                raise ValueError("Malformed training stream")
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError("Backend rejected training request")
            meta = obj["meta_info"]
            if meta["weight_version"] != policy:
                raise RuntimeError("Mixed policy")
            for field in ("weight_versions", "prefill_weight_versions"):
                for span in meta.get(field, []):
                    if span["version"] != policy:
                        raise RuntimeError(("mixed policy span", field))
            if "weight_versions" in meta:
                v = meta["weight_versions"]
                assert v[0]["start"] == 0 and v[-1]["end"] == int(meta["completion_tokens"])
            fr = meta.get("finish_reason")
            if fr and fr["type"] == "abort":
                raise RuntimeError("Backend abort")
            if prefill is None:
                prefill = meta["prompt_tokens"]
            text = obj.get("text", "")
            closed = closed or END_ID in obj["output_ids"]
            ids.extend(obj["output_ids"])
            nucleus.extend(meta.get("output_token_sampling_mask", []))
            mu.extend(meta.get("output_token_sampling_logprobs", []))
            chunks.append(text)
            chars += len(text)
            if fr:
                stop = fr["type"]
            if chars - last >= 384 and fr is None:
                last = chars
                abort, reason = event(core, tokenizer, ids, chunks, canvas, stage, closed)
                if abort:
                    stop = abort
                    break
    if check_distribution or stage == 2:
        # The actual server prompt must be the exact ids we sent with one
        # expansion of the visual placeholder. No text reconstruction.
        visual = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        slot = raw_prompt.index(visual)
        many = prefill - len(raw_prompt) + 1
        assert many > 0
        expected = raw_prompt[:slot] + [visual] * many + raw_prompt[slot + 1 :]
        actual = obj["prompt_token_ids"]
        assert actual == expected, (
            "actual prompt differs",
            stage,
            len(actual),
            len(expected),
            sum(x != y for x, y in zip(actual, expected)),
        )
    assert stop in ("stop", "eos", "length", "think_loop_abort", "ir_loop_abort"), stop
    assert 0 < len(ids) == len(mu) == len(nucleus) == int(meta["completion_tokens"]) <= budget, (
        len(ids),
        len(mu),
        len(nucleus),
        meta["completion_tokens"],
        stop,
        list(meta.keys()),
    )
    selected = np.asarray(ids, dtype=np.int32)
    if check_distribution:
        values = []
        for i, choices, prob in zip(ids, nucleus, mu, strict=True):
            assert len(choices) == len(set(choices)) == len(prob) and i in choices
            assert abs(math.fsum(math.exp(x) for x in prob) - 1) < 2e-5
            values.append(prob[choices.index(i)])
        mu = values
    scores = np.asarray(mu, dtype=np.float32)
    lengths = np.fromiter(map(len, nucleus), dtype=np.int32, count=len(ids))
    from itertools import chain

    choices = np.fromiter(chain.from_iterable(nucleus), dtype=np.int32)
    # Finite K equals the entire head width. The native sampler draws from
    # its full-vocabulary top-p distribution. The server flags overflow or
    # invalid weights as aborts. Neither an abort nor a saturated result passes.
    if lengths.max() >= VOCAB:
        raise ValueError(("saturated sampler", int(lengths.max())))
    assert 0 <= choices.min() and choices.max() < VOCAB
    assert lengths.min() > 0 and lengths.sum() == len(choices)
    assert np.isfinite(scores).all() and scores.max() <= 2e-5
    assert np.all(
        np.add.reduceat(
            (choices == np.repeat(selected, lengths)).astype(np.int32), np.cumsum(lengths) - lengths
        )
        == 1
    )
    assert np.all(np.abs(scores[lengths == 1]) <= 2e-5)
    # If the last available draw itself is EOS, it is a genuine completion.
    eot = {
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    }
    if stop == "length" and int(ids[-1]) in eot:
        stop = "eos"
    eos = stop in ("stop", "eos")
    if eos:
        assert int(ids[-1]) in {
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        }, (ids[-1], fr)
    text = tokenizer.decode(
        ids[:-1] if eos else ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if stage == 1:
        text = stage_view(text, closed, tokenizer, ids)
    return dict(
        ids=selected,
        mu=scores,
        lengths=lengths,
        choices=choices,
        text=text,
        prefill=prefill,
        stop=stop,
        reason=reason,
        rid=rid,
    )


def prompt_info(core, proc, row):
    from PIL import Image

    image = core.resolve_image_path(row)
    canvas = core.parse_canvas(row.get("canvas"))
    import meanflow_markup63 as fmt

    messages = fmt.messages(row["prompt_text"])
    prompt = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    assert prompt.count(fmt.SYSTEM) == 1 and prompt.index(fmt.SYSTEM) < prompt.index(row["prompt_text"])
    tok = proc.tokenizer
    raw_prompt = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=True, return_dict=False
    )
    assert raw_prompt == tok.encode(prompt, add_special_tokens=False), "prompt IDs differ"
    with Image.open(image) as im:
        expanded = proc(input_ids=[raw_prompt], images=[im.convert("RGB")], return_tensors="pt")["input_ids"][
            0
        ].tolist()
    visual = tok.convert_tokens_to_ids("<|image_pad|>")
    assert raw_prompt.count(visual) == 1
    slot = raw_prompt.index(visual)
    many = len(expanded) - len(raw_prompt) + 1
    assert many > 0 and expanded == raw_prompt[:slot] + [visual] * many + raw_prompt[slot + 1 :]
    if len(expanded) >= LIMIT:
        raise ValueError(("input alone exceeds context", len(expanded)))
    return image, canvas, prompt, raw_prompt, len(expanded)


def rollout(core, proc, eid, row, g, j, seed, url, policy, check_distribution=False, info=None):
    image, canvas, prompt, raw_prompt, q = info or prompt_info(core, proc, row)
    tok = proc.tokenizer
    check_end(tok, eid)

    def sample(prefix, budget, stage):
        return stream(
            core,
            tok,
            raw_prompt + prefix,
            image,
            budget,
            1.0,
            0.95,
            canvas,
            stage,
            seed + stage - 1,
            url,
            policy,
            check_distribution,
        )

    a = sample([], LIMIT - q, 1)
    assert a["prefill"] == q, (a["prefill"], q)
    parts = [a]
    forced = []
    n1 = len(a["ids"])
    if a["stop"] == "think_loop_abort":
        forced = tok.encode("\n</think>\n", add_special_tokens=False)
        assert forced.count(eid) == 1
        remaining = LIMIT - q - n1 - len(forced)
        if remaining <= 0:
            # The closing marker plus one sampled continuation would no longer fit.
            # Retain every action already drawn. Do not append a fictitious EOS.
            forced = []
            a["stop"] = "length"
            a["reason"] = "no_room_for_think_close"
        else:
            prefix = a["ids"].tolist() + forced
            b = sample(prefix, remaining, 2)
            assert b["prefill"] == q + len(prefix), (q, len(prefix), b["prefill"])
            parts.extend(
                [
                    dict(
                        ids=np.asarray(forced, np.int32),
                        mu=np.zeros(len(forced), np.float32),
                        lengths=np.ones(len(forced), np.int32),
                        choices=np.asarray(forced, np.int32),
                        text="\n</think>\n",
                    ),
                    b,
                ]
            )
    all_tokens = {
        k: (parts[0][k] if len(parts) == 1 else np.concatenate([s[k] for s in parts]))
        for k in ("ids", "mu", "lengths", "choices")
    }
    end = parts[-1]["stop"]
    stop = "abort" if end == "ir_loop_abort" else "eos" if end in ("eos", "stop") else end
    assert stop in ("abort", "eos", "length")
    text = "".join(x["text"] for x in parts)
    acts = all_tokens["ids"]
    n = len(acts) - len(forced)
    assert 0 < n <= LIMIT - q and len(acts) + q <= LIMIT
    if stop == "length":
        assert len(acts) + q == LIMIT or parts[-1]["reason"] == "no_room_for_think_close"
    reward, spans, diag = core.meanflow_distill_critic_fn(
        prompt=row["prompt_text"],
        completions=text,
        prompt_ids=[],
        completion_ids=acts[:-1].tolist() if stop == "eos" else acts.tolist(),
        stop_reason=stop,
        tokenizer=tok,
        end_think_id=eid,
        episode_id=row["episode_id"],
        gold_xml_path="",
        gold_ir_text=row["gold_sha"],
        canvas=canvas,
        image_path=image,
        system_span=(n1, len(forced)) if forced else None,
    )
    budget_penalty = 0.25 if stop == "length" else 0.0
    if budget_penalty:
        assert not diag.get("r_compile", 0.0)
    compiled = bool(diag.get("r_compile", 0.0))
    if compiled:
        assert (
            stop == "eos"
            and len(spans)
            == diag["located"]
            <= diag["pred_objects"]
            == diag["matched_objects"] + diag["extra_objects"]
        )
        cut = n1 + len(forced) if forced else acts.tolist().index(eid) + 1
        assert 0 < cut < len(acts)
    else:
        assert not spans
        cut = 0
    objects = [[int(lo), int(hi), float(v)] for lo, hi, v in (spans or [])]
    last = cut
    for lo, hi, v in objects:
        assert last <= lo < hi < len(acts) and 0.0 <= v <= 1.0
        last = hi
    return dict(
        r_picture=diag["r_picture"],
        picture=diag["picture"],
        picture_targets=diag["picture_targets"],
        native_graph=diag["native_graph"],
        ignored_images=diag["ignored_images"],
        gold_index=diag["gold_index"],
        repair=diag["repair"],
        object_spans=objects,
        canonical_pred=diag["pred_objects"],
        canonical_target=diag["target_objects"],
        canonical_match=diag["matched_objects"],
        canonical_strict=diag["matched_correct"],
        canonical_gold=diag["gold_digest"],
        canonical_status=diag.get("verdict", stop),
        cut=cut,
        think_detail=(a["reason"] if forced else ""),
        **all_tokens,
        group_idx=g,
        slot=g * 5 + j,
        policy=policy,
        seed=seed,
        episode_id=row["episode_id"],
        image_path=image,
        prompt_text=prompt,
        prompt_ids=raw_prompt,
        prompt_tokens=a["prefill"],
        completion_tokens=n,
        first_n=n1,
        forced_n=len(forced),
        finish_reason=end,
        stop_detail=parts[-1]["reason"],
        stop_reason=stop,
        think_repeat_closed=bool(forced),
        critic_reward=float(reward),
        budget_penalty=budget_penalty,
        global_reward=float(reward) - budget_penalty,
        **{k: float(diag.get(k, 0.0)) for k in ("r_compile", "r_box", "r_label", "r_recall", "r_style")},
    )
