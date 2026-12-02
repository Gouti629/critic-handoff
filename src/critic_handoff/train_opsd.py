"""TODO (Phase A, not implemented): on-policy self-distillation training loop.

Job: LoRA policy training on data/filtered_pool.jsonl with the layout recommended by Phase 0
(data/phase0/summary_filter.json). Each step: sample with rollout.make_llm(cfg, enable_lora=True) +
rollout.generate(lora_path=<latest adapter>), score student vs teacher prompts with
scoring.completion_logits, apply losses.opsd_loss, save with checkpoint.py, and evaluate periodically with
evaluation.eval_checkpoint(cfg, adapter_path=..., llm=<the rollout engine>) against the step-0 baseline in
data/phase0/summary_eval_step0.json.

Unlocks Phase 0 steps 0c (port check) and 0d (training-step timing).
"""

from __future__ import annotations


def main(*args, **kwargs):
    raise NotImplementedError("train_opsd is a Phase A TODO (unlocks 0c port check, 0d training-step timing)")
