"""TODO (Phase B, not implemented): the critic (value model) for the PPO handoff.

Job: a value head on the policy backbone (or a separate LoRA) that predicts per-token returns of the 0/1
correctness reward from grading.grade, trained on rollouts like the ones Phase 0 stores in
runs/phase0/filter_rollouts. The 200 critic held-out prompts in data/heldout.json are for checking it.

Unlocks Phase 0 step 0e (critic LR and G test).
"""

from __future__ import annotations


class Critic:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("critic.Critic is a Phase B TODO (unlocks 0e critic LR and G test)")
