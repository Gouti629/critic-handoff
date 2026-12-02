"""TODO (Phase A/B, not implemented): checkpoints.

Job: save and restore LoRA adapters (PEFT format, adapter_model.safetensors + adapter_config.json, so vLLM
can load them via rollout.lora_request and evaluation.eval_checkpoint can evaluate them), plus optimizer
state, step counters and RNG state for exact resumption. Write under runs/ (gitignored) and sync with
scripts/hub_sync.py.

Unlocks Phase 0 step 0d (training-step timing: includes adapter save + engine reload cost).
"""

from __future__ import annotations


def save(*args, **kwargs):
    raise NotImplementedError("checkpoint.save is a Phase A TODO (unlocks 0d training-step timing)")


def load(*args, **kwargs):
    raise NotImplementedError("checkpoint.load is a Phase A TODO (unlocks 0d training-step timing)")
