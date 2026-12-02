"""TODO (Phase B, not implemented): critic warm-up before the PPO handoff.

Job: train critic.Critic on rollouts of a frozen policy checkpoint (losses.value_loss), and report value
accuracy on the critic held-out prompts listed in data/heldout.json.

Unlocks Phase 0 step 0e (critic LR and G test).
"""

from __future__ import annotations


def main(*args, **kwargs):
    raise NotImplementedError("train_critic is a Phase B TODO (unlocks 0e critic LR and G test)")
