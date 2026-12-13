"""MeanFlow DMD v6 distillation training entrypoint."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from areal import PPOTrainer
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.utils.hf_utils import load_hf_processor_and_tokenizer

from dataset import MeanFlowDistillDataset
from gdpo import apply_gdpo_to_rollout_batch
from meanflow_release import manifest


def validate_distill_contract(config: GRPOConfig) -> None:
    """Fail fast if any score-centering or packing invariant is violated."""
    if not config.rollout.backend.startswith("sglang:"):
        raise ValueError(f"Unexpected inference backend: {config.rollout.backend!r}")
    if config.actor.use_score_centering:
        if not config.gconfig.score_centering_top_k:
            raise ValueError("Enable gconfig.score_centering_top_k=128 when actor.use_score_centering=true.")
        if config.actor.recompute_logprob or config.actor.use_decoupled_loss:
            raise ValueError("Score centering requires recompute_logprob=false and use_decoupled_loss=false.")
        if (
            config.gconfig.temperature != 1.0
            or config.gconfig.top_p != 1.0
            or config.gconfig.top_k not in (-1, int(1e8))
        ):
            raise ValueError("Score centering requires untruncated sampling: temperature=1.0, top_p=1.0, top_k=-1.")
    if config.gconfig.min_new_tokens < 1:
        raise ValueError("Set gconfig.min_new_tokens >= 1.")
    if config.actor.mb_spec.max_tokens_per_mb < (config.sglang.context_length or 0):
        raise ValueError(
            f"max_tokens_per_mb ({config.actor.mb_spec.max_tokens_per_mb}) "
            f"must be >= context_length ({config.sglang.context_length})."
        )
    if config.actor.kl_ctl > 0 and config.ref is None:
        raise ValueError("actor.kl_ctl > 0 requires a valid ref config block.")


def _export_worker_pythonpath() -> None:
    here = str(Path(__file__).resolve().parent)
    code_dir = os.environ.get("RL_CODE_DIR", here)
    parts = [p for p in [here, code_dir, os.environ.get("PYTHONPATH", "")] if p]
    os.environ["PYTHONPATH"] = ":".join(dict.fromkeys(parts))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main(args: list[str]) -> None:
    _export_worker_pythonpath()
    config, _ = load_expr_config(args, GRPOConfig)
    validate_distill_contract(config)

    processor, _ = load_hf_processor_and_tokenizer(config.tokenizer_path)

    train_dataset = MeanFlowDistillDataset(
        jsonl_path=config.train_dataset.path,
        processor=processor,
        enable_thinking=True,
        sort_by_complexity=True,
        lpt_window_size=16,
        max_objects=350,
    )
    valid_dataset = MeanFlowDistillDataset(
        jsonl_path=config.valid_dataset.path,
        processor=processor,
        enable_thinking=True,
        sort_by_complexity=False,
    )

    release = manifest()
    print("MEANFLOW_REWARD", json.dumps(release, sort_keys=True), flush=True)
    workflow_kwargs = dict(
        reward_signature=release["reward_signature"],
        reward_fn="critic.meanflow_distill_critic_fn",
        gconfig=config.gconfig,
        tokenizer=config.tokenizer_path,
        processor=config.tokenizer_path,
        enable_thinking=True,
    )
    eval_workflow_kwargs = dict(workflow_kwargs)
    eval_workflow_kwargs["gconfig"] = config.gconfig.new(
        n_samples=1,
        temperature=0.6,
        top_p=0.95,
        score_centering_top_k=0,
    )

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        _orig_compute_advantages = trainer.actor.compute_advantages
        _group_size = int(config.gconfig.n_samples)

        def _gdpo_compute_advantages(rollout_batch, *a, **kw):
            apply_gdpo_to_rollout_batch(rollout_batch, group_size=_group_size)
            return _orig_compute_advantages(rollout_batch, *a, **kw)

        trainer.actor.compute_advantages = _gdpo_compute_advantages
        trainer.train(
            workflow="workflow.MeanFlowDistillWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow="workflow.MeanFlowDistillWorkflow",
            eval_workflow_kwargs=eval_workflow_kwargs,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
