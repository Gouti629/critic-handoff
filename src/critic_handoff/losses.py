"""TODO (Phase A/B, not implemented): training losses.

Job: the per-token on-policy self-distillation loss on student rollouts (teacher = the same model given the
reference solution, scored with scoring.completion_logits + scoring.per_token_fkl, whose gradient w.r.t.
the student logits is p_S - p_T), the PPO clipped policy surrogate, and the value loss for the critic.

Unlocks Phase 0 step 0c (port check): reproduce the reference OPSD loss numbers on fixed rollouts before
any training run.
"""

from __future__ import annotations


def opsd_loss(*args, **kwargs):
    raise NotImplementedError("losses.opsd_loss is a Phase A TODO (unlocks 0c port check)")


def ppo_policy_loss(*args, **kwargs):
    raise NotImplementedError("losses.ppo_policy_loss is a Phase B TODO")


def value_loss(*args, **kwargs):
    raise NotImplementedError("losses.value_loss is a Phase B TODO (see 0e critic LR and G test)")
