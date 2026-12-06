"""TODO (Phase B, not implemented): PPO handoff from an OPSD checkpoint.

Job: continue from a Phase A adapter with PPO (losses.ppo_policy_loss + critic.ValueModel) on the 0/1 reward
from grading.grade, ramping from the distillation signal to the PPO objective, and evaluate with
evaluation.eval_checkpoint.

Unlocks Phase 0 steps 0f (ramp constant C) and 0g (policy LR check).
"""

from __future__ import annotations


def main(*args, **kwargs):
    raise NotImplementedError("train_ppo is a Phase B TODO (unlocks 0f ramp constant C, 0g policy LR check)")
