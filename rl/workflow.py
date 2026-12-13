"""MeanFlow DMD v6 workflow: 64K chunked rollout + two-stage loop early-abort + score centering."""

from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Callable
from typing import Any, cast

import torch

from areal import workflow_context
from areal.api import InferenceEngine, ModelRequest, ModelResponse
from areal.utils import stats_tracker
from areal.utils.dynamic_import import import_from_string
from areal.utils.image import image2base64
from areal.utils.perf_tracer import trace_session
from areal.utils.score_centering import trajectory_heads
from areal.workflow.vision_rlvr import VisionRLVRWorkflow

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_ID_RE = re.compile(r"\"id\"\s*:\s*\"[^\"]+\"")
_XY_RE = re.compile(r"\"([xy])\"\s*:\s*(-?\d+(?:\.\d+)?)")


def detect_generation_loop(text: str, canvas: list[int] | None = None) -> tuple[bool, str]:
    """Two-stage loop detector for <think> and IR JSONL chunks.

    Returns (is_loop, reason).
    """
    if "</think>" not in text:
        # Stage 1: <think> repetition detection
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 24]
        if len(lines) >= 5:
            counts: dict[str, int] = {}
            for ln in lines:
                counts[ln] = counts.get(ln, 0) + 1
                if counts[ln] >= 5:
                    return True, "think_repeat_line"
        # Sliding n-gram check on tail for inline repetition without newlines
        tail = text[-2400:]
        if len(tail) >= 320:
            step = 48
            seen: dict[str, int] = {}
            for i in range(0, len(tail) - 48, 24):
                seg = tail[i : i + step].strip()
                if len(seg) >= 32:
                    seen[seg] = seen.get(seg, 0) + 1
                    if seen[seg] >= 5:
                        return True, "think_repeat_ngram"
        return False, ""

    # Stage 2: IR JSONL repetition / coordinate drift detection
    ir_part = text.split("</think>", 1)[1]
    raw_lines = ir_part.splitlines()
    non_empty = [ln.strip() for ln in raw_lines if ln.strip()]
    if not non_empty:
        return False, ""

    # 2a. Single overlong line loop
    for ln in non_empty[-8:]:
        if len(ln) > 2048:
            return True, "ir_overlong_line"

    # 2b. Consecutive isomorphic template repetition (repeat_sig_loop)
    def _sig(s: str) -> str:
        s = _ID_RE.sub("\"id\":\"#\"", s)
        return _NUM_RE.sub("#", s)[:160]

    recent = non_empty[-40:]
    sigs = [_sig(ln) for ln in recent]
    streak = 1
    for i in range(1, len(sigs)):
        if sigs[i] == sigs[i - 1] and len(sigs[i]) >= 24:
            streak += 1
            if streak >= 8:
                return True, "ir_repeat_sig_streak"
        else:
            streak = 1

    # 2c. Coordinate drift out-of-bounds (coord_drift_oob)
    cw = float(canvas[0]) if canvas and len(canvas) == 2 and canvas[0] > 0 else 1000.0
    ch = float(canvas[1]) if canvas and len(canvas) == 2 and canvas[1] > 0 else 1000.0
    oob_streak = 0
    for ln in non_empty[-16:]:
        coords = _XY_RE.findall(ln)
        if not coords:
            oob_streak = 0
            continue
        is_oob = False
        for axis, val_s in coords:
            val = float(val_s)
            lim = cw if axis == "x" else ch
            if val < -0.5 * lim or val > 1.8 * lim:
                is_oob = True
                break
        if is_oob:
            oob_streak += 1
            if oob_streak >= 6:
                return True, "ir_coord_drift_oob"
        else:
            oob_streak = 0

    return False, ""


class MeanFlowDistillWorkflow(VisionRLVRWorkflow):
    """Vision workflow + 64K chunked loop early-abort + top-k score centering heads."""

    CHUNK_TOKENS = 8192

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._reward_signature = kwargs.pop("reward_signature", None)
        super().__init__(*args, **kwargs)
        end_ids = self.tokenizer.encode("</think>", add_special_tokens=False)
        self._end_think_id = int(end_ids[-1]) if end_ids else -1

    @trace_session("reward")
    async def _compute_rewards(
        self,
        resp: ModelResponse,
        prompt_str: str,
        task_data: dict[str, Any],
    ) -> float:
        if isinstance(self.reward_fn, str):
            self.reward_fn = import_from_string(self.reward_fn)

        completions_str = self.tokenizer.decode(resp.output_tokens, skip_special_tokens=True)
        critic_kwargs = {k: v for k, v in task_data.items() if k != "images"}

        if self._reward_signature is not None:
            critic_kwargs["reward_signature"] = self._reward_signature
        out = await asyncio.to_thread(
            self.reward_fn,
            prompt=prompt_str,
            completions=completions_str,
            prompt_ids=resp.input_tokens,
            completion_ids=resp.output_tokens,
            stop_reason=resp.stop_reason,
            tokenizer=self.tokenizer,
            end_think_id=self._end_think_id,
            **critic_kwargs,
        )

        seg_spans = []
        if isinstance(out, tuple) and len(out) == 3:
            score, seg_spans, diag = float(out[0]), list(out[1]), dict(out[2])
        elif isinstance(out, tuple) and len(out) == 2:
            score, diag = float(out[0]), dict(out[1])
        else:
            score, diag = float(out), {}

        if diag:
            stats_tracker.get(workflow_context.stat_scope()).scalar(**diag)
        if not hasattr(self, "_seg_spans_cache"):
            self._seg_spans_cache = {}
        gdpo_vec = [
            float(diag.get("r_compile", 0.0)),
            float(diag.get("r_recall", 0.0)),
            float(diag.get("r_box", 0.0)),
            float(diag.get("r_style", 0.0)),
            float(diag.get("r_label", 0.0)),
        ]
        self._seg_spans_cache[id(resp)] = (seg_spans, float(diag.get("missing_ratio", 0.0)), gdpo_vec)
        return score

    async def _generate_with_loop_abort(
        self,
        engine: InferenceEngine,
        base_input_ids: list[int],
        byte_images: list[str],
        vision_msg_vllm: Any,
        max_total_new_tokens: int,
        canvas: list[int] | None,
    ) -> tuple[ModelResponse, bool, str]:
        """Generate in CHUNK_TOKENS slices using Radix Cache; abort immediately on loop."""
        acc_tokens: list[int] = []
        acc_logprobs: list[float] = []
        acc_versions: list[int] = []
        acc_head_ids: list[list[int]] | None = [] if self.gconfig.score_centering_top_k else None
        acc_head_lps: list[list[float]] | None = [] if self.gconfig.score_centering_top_k else None

        final_stop_reason = "length"
        loop_aborted = False
        loop_reason = ""
        last_resp: ModelResponse | None = None

        traj_rid = uuid.uuid4().hex
        max_ctx_tokens = int(getattr(self.gconfig, "max_tokens", 65536) or 65536)
        while len(acc_tokens) < max_total_new_tokens:
            rem = max_total_new_tokens - len(acc_tokens)
            cur_input_ids = base_input_ids + acc_tokens
            ctx_budget = max_ctx_tokens - len(cur_input_ids)
            if ctx_budget <= 0:
                final_stop_reason = "length"
                break
            step_max = min(self.CHUNK_TOKENS, rem, ctx_budget)
            req = ModelRequest(
                rid=traj_rid,
                input_ids=cur_input_ids,
                image_data=byte_images,
                vision_msg_vllm=vision_msg_vllm,
                gconfig=self.gconfig.new(
                    n_samples=1,
                    max_new_tokens=step_max,
                ),
                tokenizer=self.tokenizer,
                processor=self.processor,
            )
            resp = await engine.agenerate(req)
            last_resp = resp
            if resp.output_tokens:
                acc_tokens.extend(resp.output_tokens)
                acc_logprobs.extend(resp.output_logprobs)
                acc_versions.extend(resp.output_versions)
                if acc_head_ids is not None and resp.sampler_head_ids is not None:
                    acc_head_ids.extend(resp.sampler_head_ids)
                if acc_head_lps is not None and resp.sampler_head_logprobs is not None:
                    acc_head_lps.extend(resp.sampler_head_logprobs)

            if resp.stop_reason != "length":
                final_stop_reason = resp.stop_reason
                break
            if not resp.output_tokens:
                final_stop_reason = "length"
                break

            # Run two-stage loop check on accumulated decoded output
            decoded = self.tokenizer.decode(acc_tokens, skip_special_tokens=True)
            is_loop, reason = detect_generation_loop(decoded, canvas=canvas)
            if is_loop:
                loop_aborted = True
                loop_reason = reason
                final_stop_reason = "abort"
                break

        merged = ModelResponse(
            input_tokens=base_input_ids,
            output_tokens=acc_tokens,
            output_logprobs=acc_logprobs,
            output_versions=acc_versions,
            stop_reason=final_stop_reason,  # type: ignore[arg-type]
            tokenizer=self.tokenizer,
            input_images=byte_images,
            processor=self.processor,
            sampler_head_ids=acc_head_ids if acc_head_ids is not None else None,
            sampler_head_logprobs=acc_head_lps if acc_head_lps is not None else None,
        )
        return merged, loop_aborted, loop_reason

    async def arun_episode(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        if isinstance(self.reward_fn, str):
            self.reward_fn = import_from_string(self.reward_fn)

        processor_callable = cast(Callable[..., dict[str, Any]], self.processor)

        def process_input() -> dict[str, Any]:
            out = dict(
                processor_callable(
                    images=data["images"],
                    text=data["messages"],
                    padding=False,
                    return_tensors="pt",
                )
            )
            out["_image_b64"] = image2base64(data["images"])
            return out

        processor_cache = workflow_context.get().processor_cache
        if processor_cache is None:
            processed_input = process_input()
        else:
            cache_key = processor_cache.make_key(
                "meanflow_dmd_distill_v6",
                id(self.processor),
                data.get("episode_id", id(data)),
            )
            cached_input = await processor_cache.aget_or_compute(
                cache_key, process_input
            )
            processed_input = dict(cached_input)

        input_ids: list[int] = processed_input["input_ids"].tolist()[0]
        token_types = processed_input.get("mm_token_type_ids")
        if token_types is None:
            token_types = self._infer_mm_token_type_ids(
                self.processor, processed_input["input_ids"]
            )
        mm_token_type_ids = token_types.tolist()[0] if token_types is not None else None

        byte_images = processed_input["_image_b64"]
        vision_msg_vllm = [data["messages_chat"]] if "messages_chat" in data else None
        max_new = min(int(self.gconfig.max_new_tokens), 65536 - len(input_ids) - 256)
        max_new = max(1024, max_new)

        resp, loop_aborted, _loop_reason = await self._generate_with_loop_abort(
            engine=engine,
            base_input_ids=input_ids,
            byte_images=byte_images,
            vision_msg_vllm=vision_msg_vllm,
            max_total_new_tokens=max_new,
            canvas=data.get("canvas"),
        )

        prompt_str = self.tokenizer.decode(input_ids)
        score = await self._compute_rewards(resp, prompt_str, data)
        seg_spans, missing_ratio, gdpo_vec = getattr(self, "_seg_spans_cache", {}).pop(
            id(resp), ([], 0.0, [0.0, 0.0, 0.0, 0.0, 0.0])
        )

        seq = resp.input_tokens + resp.output_tokens
        logprobs = [0.0] * resp.input_len + resp.output_logprobs
        loss_mask = [0] * resp.input_len + [1] * resp.output_len
        versions = [-1] * resp.input_len + resp.output_versions
        turn_ids = [-1] * resp.input_len + [0] * resp.output_len

        multi_modal_input = [{"pixel_values": processed_input["pixel_values"]}]
        if "image_grid_thw" in processed_input:
            multi_modal_input[0]["image_grid_thw"] = processed_input["image_grid_thw"]

        token_rewards = torch.zeros(len(seq), dtype=torch.float32)
        last_comp_hi = resp.input_len
        if seg_spans and len(seg_spans) >= 2 and not loop_aborted:
            comp_vals = [float(v) for _, _, v in seg_spans]
            comp_mean = sum(comp_vals) / len(comp_vals)
            local_weight = 0.35
            for s_tok, e_tok, val in seg_spans:
                lo = resp.input_len + max(0, int(s_tok))
                hi = resp.input_len + min(resp.output_len, int(e_tok))
                if hi > lo:
                    token_rewards[lo:hi] = local_weight * (float(val) - comp_mean)
                    if hi > last_comp_hi:
                        last_comp_hi = hi
        # Tail missing_ratio penalty disabled (per v7.1 design)

        # IMPORTANT:
        # - Normal over-length truncation (not loop) -> is_truncated=True -> masked by mask_no_eos_with_zero
        # - Loop early-abort -> is_truncated=False -> keeps negative reward gradient to suppress loops!
        # 80% IR / 20% <think> segment gradient weighting (exact under seq_mean)
        seg_adv_scale = torch.ones(len(seq), dtype=torch.float32)
        if self._end_think_id in resp.output_tokens and not loop_aborted:
            et_pos = resp.output_tokens.index(self._end_think_id)
            l_think = et_pos + 1
            l_ir = resp.output_len - l_think
            if l_think > 0 and l_ir > 0:
                l_tot = float(resp.output_len)
                m_think = 0.20 * (l_tot / float(l_think))
                m_ir = min(0.80 * (l_tot / float(l_ir)), 8.0)
                seg_adv_scale[resp.input_len : resp.input_len + l_think] = m_think
                seg_adv_scale[resp.input_len + l_think : resp.input_len + resp.output_len] = m_ir

        is_trunc = (resp.stop_reason == "length") and (not loop_aborted)

        result: dict[str, Any] = {
            "input_ids": torch.tensor(seq, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.int32).unsqueeze(0),
            "logprobs": torch.tensor(logprobs, dtype=torch.float32).unsqueeze(0),
            "multi_modal_input": multi_modal_input,
            "versions": torch.tensor(versions, dtype=torch.int32).unsqueeze(0),
            "turn_ids": torch.tensor(turn_ids, dtype=torch.int32).unsqueeze(0),
            "attention_mask": torch.ones(len(seq), dtype=torch.bool).unsqueeze(0),
            "rewards": torch.tensor(score, dtype=torch.float32).unsqueeze(0),
            "gdpo_vec": torch.tensor(gdpo_vec, dtype=torch.float32).unsqueeze(0),
            "token_rewards": token_rewards.unsqueeze(0),
            "seg_adv_scale": seg_adv_scale.unsqueeze(0),
            "is_truncated": torch.tensor([is_trunc], dtype=torch.bool),
        }
        if mm_token_type_ids is not None:
            result["mm_token_type_ids"] = torch.tensor(
                mm_token_type_ids + [0] * resp.output_len, dtype=torch.long
            ).unsqueeze(0)

        if self.gconfig.score_centering_top_k:
            sc_heads = trajectory_heads(resp, self.gconfig.score_centering_top_k)
            for k, v in sc_heads.items():
                result[k] = v.unsqueeze(0)

        stats_tracker.get(workflow_context.stat_scope()).scalar(
            output_len=float(resp.output_len),
            is_truncated=float(is_trunc),
            loop_aborted=float(loop_aborted),
        )
        return result
