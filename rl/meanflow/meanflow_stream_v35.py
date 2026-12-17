"""Eval uses native action IDs including on a forced thought-to-answer transition."""

from __future__ import annotations
import json
from meanflow_transport import generate
import meanflow_core_v10 as core
from meanflow_boundary_v35 import check_end, END_ID, event, stage_view
from meanflow_trace_v76 import prompt_info


def stream_generate_once(url, tokenizer, prompt, image, budget, temp, top_p, canvas, stage, prefill):
    assert stage in (1, 2) and 0 < budget <= 131072
    params = dict(
        max_new_tokens=budget,
        temperature=temp,
        top_p=top_p,
        skip_special_tokens=False,
        no_stop_trim=True,
        sampling_seed=core._sampling.seed + stage - 1,
    )
    payload = dict(
        input_ids=prompt,
        image_data=image,
        stream=True,
        sampling_params=params,
        return_prompt_token_ids=(stage == 2),
    )
    tokens = []
    chunks = []
    chars = last = 0
    closed = False
    stop = None
    reason = ""
    with generate(url, payload, (30, 600)) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=32768):
            if not line:
                continue
            if not line.startswith(b"data:"):
                raise RuntimeError("Malformed evaluation stream")
            packet = line[5:].strip()
            if packet == b"[DONE]":
                break
            obj = json.loads(packet)
            if "error" in obj:
                raise RuntimeError("Backend rejected evaluation request")
            meta = obj["meta_info"]
            assert meta["weight_version"] == core._sampling.policy
            assert int(meta["prompt_tokens"]) == prefill
            fr = meta.get("finish_reason")
            if fr is not None:
                stop = fr["type"] if isinstance(fr, dict) else fr
                if stop == "abort":
                    raise RuntimeError("Backend abort")
            chunk = obj.get("text", "")
            chunks.append(chunk)
            chars += len(chunk)
            closed = closed or END_ID in obj["output_ids"]
            tokens.extend(obj["output_ids"])
            if fr is None and chars - last >= 384:
                last = chars
                flag, reason = event(core, tokenizer, tokens, chunks, canvas, stage, closed)
                if flag:
                    stop = flag
                    break
    assert 0 < len(tokens) == int(meta["completion_tokens"]) <= budget
    if stage == 2:
        vis = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        slot = prompt.index(vis)
        assert (
            obj["prompt_token_ids"]
            == prompt[:slot] + [vis] * (prefill - len(prompt) + 1) + prompt[slot + 1 :]
        )
    assert stop in ("stop", "eos", "length", "think_loop_abort", "ir_loop_abort"), stop
    eos_ids = {
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    }
    if stop == "length" and tokens[-1] in eos_ids:
        stop = "eos"
    if stop in ("eos", "stop"):
        assert tokens[-1] in eos_ids
        stop = "eos"
    if stop == "length":
        assert len(tokens) == budget
    return tokens, stop, reason


def rollout_one(
    row, group_idx, processor, end_think_id, rollout_url, context_length, max_new_tokens, temperature, top_p
):
    image, canvas, prompt, raw, q = prompt_info(core, processor, row)
    tok = processor.tokenizer
    check_end(tok, end_think_id)
    assert (
        max_new_tokens == 131072
        and context_length >= q + max_new_tokens
        and temperature == 0.6
        and top_p == 0.95
    )

    def sample(prefix, budget, stage):
        return stream_generate_once(
            rollout_url, tok, raw + prefix, image, budget, temperature, top_p, canvas, stage, q + len(prefix)
        )

    ids, stop, reason = sample([], max_new_tokens, 1)
    n1 = len(ids)
    forced = []
    think_detail = reason if stop == "think_loop_abort" else ""
    if stop == "think_loop_abort":
        assert end_think_id not in ids
        closure = tok.encode("\n</think>\n", add_special_tokens=False)
        assert closure.count(end_think_id) == 1
        remaining = min(max_new_tokens - n1, context_length - q - n1 - len(closure))
        if remaining > 0:
            forced = closure
            tail, stop, reason = sample(ids + forced, remaining, 2)
            ids += forced + tail
        else:
            stop = "length"
            reason = "no_room_for_think_close"
    if stop == "ir_loop_abort":
        stop = "abort"
    assert stop in ("eos", "abort", "length")
    count = len(ids) - len(forced)
    assert 0 < count <= max_new_tokens and len(ids) + q <= context_length
    actions = ids[:-1] if stop == "eos" else ids
    text = tok.decode(actions, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    text = stage_view(text, end_think_id in actions, tok, actions)
    reward, _, diag = core.meanflow_distill_critic_fn(
        prompt=row["prompt_text"],
        completions=text,
        prompt_ids=[],
        completion_ids=actions,
        stop_reason=stop,
        tokenizer=tok,
        end_think_id=end_think_id,
        episode_id=row["episode_id"],
        gold_xml_path="",
        gold_ir_text=row["ir_text"],
        canvas=canvas,
        image_path=image,
        system_span=(n1, len(forced)) if forced else None,
    )
    thinking = n1 if forced else actions.index(end_think_id) if end_think_id in actions else len(actions)
    body = len(actions) - len(forced) - thinking - int(not forced and end_think_id in actions)
    assert thinking >= 0 and body >= 0
    # The fixed-set article contains no sampled token offsets. Keep image diagnostics for replay.
    p = diag["picture"]
    if p is not None:
        for item in p["items"]:
            item.pop("lo")
            item.pop("hi")
    return dict(
        picture=p,
        r_picture=diag["r_picture"],
        picture_targets=diag["picture_targets"],
        native_graph=diag["native_graph"],
        think_content=thinking,
        body_content=body,
        sampled_think_close=bool(not forced and end_think_id in actions),
        group_idx=group_idx,
        episode_id=row["episode_id"],
        image_path=image,
        prompt_text=prompt,
        completion_text=text + ("<|im_end|>" if stop == "eos" else ""),
        completion_tokens=count,
        prompt_tokens=q,
        forced_n=len(forced),
        first_n=n1,
        think_detail=think_detail,
        stop_detail=reason,
        stop_reason=stop,
        finish_reason={"eos": "stop", "abort": "ir_loop_abort", "length": "length"}[stop],
        think_repeat_closed=bool(forced),
        global_reward=float(reward),
        **{k: float(diag.get(k, 0)) for k in ("r_compile", "r_recall", "r_box", "r_style", "r_label")},
    )
