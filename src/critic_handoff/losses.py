"""Training losses. Phase A: on-policy self-distillation (OPSD); the critic: value_loss. The PPO policy loss is a
Phase B TODO stub.

OPSD, per completion position t, over the full vocabulary:

    D_t = KL(p_T(. | x, y*, y_<t) || p_S(. | x, y_<t)) = sum_v p_T (log p_T - log p_S)

p_T is the teacher (the base model, adapter off, prompted with the reference solution y*) and p_S the student
(base + LoRA, plain prompt), both scored on the student's own sampled tokens. Two arms:

    van:  L = sum_t m_t D_t / N                          N = valid tokens in the WHOLE step
    sq:   L = sum_t m_t c_t D_t / C,  c_t = min(sg(D_t), tau),  C = sum_t m_t c_t over the WHOLE step
          i.e. weights w_t = c_t / mean_valid(c) with mean 1. tau = train.sq_weight_cap_nats; tau = None
          (uncapped) gives c_t = sg(D_t) and C = S = sum_t m_t D_t: w_t = sg(D_t) / mean_valid(sg(D_t)).

Nothing autograds through log_softmax. The gradient of D_t w.r.t. the student logits is exactly p_S - p_T, so
opsd_backward computes, per micro-batch, in fp32 chunks of positions under no_grad,

    G_t = c_t (p_S - p_T) m_t,    c_t = 1 (van) or min(D_t, tau) (sq; D_t when uncapped),

casts G to the logits dtype and calls ``student_logits.backward(G)``: the LoRA ``.grad`` accumulates
sum_t c_t m_t dD_t/dtheta. The normalizer is only known once the whole step is scored (sq needs C), so after
the last micro-batch finalize_grads divides every ``.grad`` by N (van) or C (sq) ("deferred normalization").
Micro-batching is then exact for both arms. The logged loss is sum D / N (van) or sum c D / sum c (sq).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch

ARMS = ("van", "sq")


def check_arm(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"unknown OPSD arm {arm!r}; expected one of {ARMS}")
    return arm


@dataclass
class OPSDStats:
    """One micro-batch. Per-token tensors are (B, T), fp32, detached, on the logits' device, 0 where masked."""

    D: torch.Tensor  # KL(p_T || p_S) at each position
    r: torch.Tensor  # log p_T(y_t) - log p_S(y_t)
    logp_s: torch.Tensor  # student log-prob of the sampled token
    logp_t: torch.Tensor  # teacher log-prob of the sampled token
    n_tokens: int  # valid positions: sum of the mask
    sum_D: float  # sum_t m_t D_t
    sum_cD: float  # sum_t m_t c_t D_t: sum D (van), sum D^2 (sq uncapped), sum min(D, tau) D (sq capped)
    sum_c: float  # sum_t m_t c_t: N (van), sum D (sq uncapped), sum min(D, tau) (sq capped)


def check_cap(arm: str, tau: float | None) -> float | None:
    """tau, the sq weight cap in nats: None (uncapped) or a finite number > 0, and only for the sq arm."""
    if tau is None:
        return None
    if arm != "sq":
        raise ValueError(f"the weight cap tau applies to the sq arm only, not {arm!r}")
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not (math.isfinite(tau) and tau > 0):
        raise ValueError(f"the weight cap tau must be a finite number > 0 (nats), got {tau!r}")
    return float(tau)


def opsd_backward(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    arm: str,
    chunk_size: int = 64,
    tau: float | None = None,
) -> OPSDStats:
    """Accumulate the un-normalized OPSD gradient of one micro-batch into the parameters behind student_logits.

    student_logits: (B, T, V), part of the autograd graph (row t predicts completion token t, as returned by
    scoring.completion_logits). teacher_logits: (B, T, V), no graph needed. mask: (B, T) bool, True on
    completion tokens (an EOS that vLLM returned is a completion token). targets: (B, T) sampled token ids.
    tau: the sq arm's weight cap in nats (c_t = min(D_t, tau)); None is uncapped. Call finalize_grads with the
    step's N (van) or C = sum of sum_c (sq) once every micro-batch of the step has been through here.
    """
    check_arm(arm)
    tau = check_cap(arm, tau)
    if student_logits.dim() != 3 or student_logits.shape != teacher_logits.shape:
        raise ValueError(f"logits shapes {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)} differ "
                         "or are not (B, T, V)")
    B, T, _ = student_logits.shape
    if tuple(mask.shape) != (B, T) or tuple(targets.shape) != (B, T):
        raise ValueError(f"mask {tuple(mask.shape)} and targets {tuple(targets.shape)} must be {(B, T)}")
    if not student_logits.requires_grad:
        raise ValueError("student_logits does not require grad: run the student forward with grad enabled")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    device = student_logits.device
    mask = mask.to(device=device, dtype=torch.bool)
    targets = targets.to(device=device, dtype=torch.long)
    D = torch.zeros((B, T), dtype=torch.float32, device=device)
    logp_s = torch.zeros_like(D)
    logp_t = torch.zeros_like(D)
    grad = torch.zeros_like(student_logits, requires_grad=False)
    with torch.no_grad():
        for start in range(0, T, chunk_size):
            end = min(T, start + chunk_size)
            m = mask[:, start:end]
            log_s = torch.log_softmax(student_logits[:, start:end].detach().float(), dim=-1)
            log_t = torch.log_softmax(teacher_logits[:, start:end].detach().float(), dim=-1)
            p_t = log_t.exp()
            d = torch.where(m, (p_t * (log_t - log_s)).sum(-1), 0.0)
            idx = targets[:, start:end].unsqueeze(-1)
            D[:, start:end] = d
            logp_s[:, start:end] = torch.where(m, log_s.gather(-1, idx).squeeze(-1), 0.0)
            logp_t[:, start:end] = torch.where(m, log_t.gather(-1, idx).squeeze(-1), 0.0)
            # c_t m_t (d is already 0 where masked). Uncapped sq uses d itself, exactly as before the cap existed.
            coeff = m.float() if arm == "van" else d if tau is None else d.clamp(max=tau)
            g = log_s.exp_().sub_(p_t).mul_(coeff.unsqueeze(-1))  # (p_S - p_T) c_t m_t, in place over log_s
            # where() rather than the multiply alone: a non-finite logit at a padded position must not leak in.
            grad[:, start:end] = torch.where(m.unsqueeze(-1), g, 0.0).to(grad.dtype)
            del log_s, log_t, p_t, g
    student_logits.backward(grad)
    del grad
    sum_D = float(D.sum())
    n_tokens = int(mask.sum())
    if arm == "van":
        sum_c, sum_cD = float(n_tokens), sum_D
    elif tau is None:
        sum_c, sum_cD = sum_D, float((D * D).sum())
    else:
        c = D.clamp(max=tau)  # 0 where masked, like D
        sum_c, sum_cD = float(c.sum()), float((c * D).sum())
    return OPSDStats(
        D=D,
        r=logp_t - logp_s,
        logp_s=logp_s,
        logp_t=logp_t,
        n_tokens=n_tokens,
        sum_D=sum_D,
        sum_cD=sum_cD,
        sum_c=sum_c,
    )


def normalize_grads(params: Iterable[torch.Tensor], denom: float, what: str = "gradient") -> float:
    """Deferred normalization: divide every accumulated ``.grad`` by ``denom`` (> 0, finite); returns it."""
    denom = float(denom)
    if not (math.isfinite(denom) and denom > 0):
        raise ValueError(f"cannot normalize the {what}: denominator {denom}")
    for p in params:
        if p.grad is not None:
            p.grad.div_(denom)
    return denom


def finalize_grads(params: Iterable[torch.Tensor], arm: str, N: int, C: float) -> float:
    """Divide every accumulated ``.grad`` by the step's normalizer, N (van) or C = sum_t m_t c_t (sq: the sum of
    every micro-batch's OPSDStats.sum_c; sum D when uncapped); returns it.

    Call after the last micro-batch and before clipping, so the clip sees the gradient of the true loss.
    """
    check_arm(arm)
    denom = float(N) if arm == "van" else float(C)
    if not (math.isfinite(denom) and denom > 0):
        raise ValueError(f"cannot normalize the {arm} gradient: N={N}, C={C}")
    return normalize_grads(params, denom, f"{arm} gradient")


def loss_value(arm: str, N: int, sum_D: float, sum_cD: float, sum_c: float | None = None) -> float:
    """The step's loss as logged: sum D / N (van) or sum c D / sum c (sq); sum_c defaults to sum_D (uncapped,
    where sum_cD = sum D^2)."""
    check_arm(arm)
    if arm == "van":
        return sum_D / N if N else float("nan")
    denom = sum_D if sum_c is None else sum_c
    return sum_cD / denom if denom > 0 else float("nan")


def sq_weight_stats(D, tau: float | None = None) -> dict:
    """The sq arm's weights as used, w = c / mean(c) with c = min(D, tau) (c = D uncapped), over a step's valid
    tokens; logged for both arms (van with tau None: what sq would weigh).

    sq_w_mean is 1 by construction; sq_w_max is the largest weight; sq_eff_token_frac = (sum w)^2 / (n sum w^2)
    is in (0, 1]: 1 when every token weighs the same, ~k/n when k tokens carry all the weight. sq_capped_frac is
    the share of valid tokens with D > tau (None uncapped).
    """
    d = np.asarray(D, dtype=np.float64).ravel()
    c = d if tau is None else np.minimum(d, tau)
    total = float(c.sum())
    capped = None if tau is None or d.size == 0 else float((d > tau).mean())
    if d.size == 0 or total <= 0:
        return {"sq_w_mean": None, "sq_w_max": None, "sq_eff_token_frac": None, "sq_capped_frac": capped}
    w = c * (d.size / total)
    return {
        "sq_w_mean": float(w.mean()),
        "sq_w_max": float(w.max()),
        "sq_eff_token_frac": float(w.sum() ** 2 / (d.size * float((w * w).sum()))),
        "sq_capped_frac": capped,
    }


def ppo_policy_loss(*args, **kwargs):
    raise NotImplementedError("losses.ppo_policy_loss is a Phase B TODO")


def value_loss(values: torch.Tensor, mask: torch.Tensor, returns: torch.Tensor) -> tuple[torch.Tensor, int]:
    """The critic's masked squared error, un-normalized: (sum_t m_t (V_t - R)^2, number of valid positions).

    values: (B, T) V(s_t), part of the autograd graph (critic.ValueModel.values). mask: (B, T) bool, True on
    completion tokens. returns: (B,) per-rollout return, broadcast over the positions (gamma = lambda = 1: every
    position's target is the final reward R), or (B, T) per-position targets.

    The loss is sum / N with N the valid positions of the whole optimizer minibatch. Call ``.backward()`` on the
    sum of every micro-batch, then normalize_grads(params, N) once (deferred normalization, as finalize_grads
    does for OPSD): the gradient is then exactly that of the minibatch's masked MSE, however it was split.
    """
    if values.dim() != 2 or tuple(mask.shape) != tuple(values.shape):
        raise ValueError(f"values {tuple(values.shape)} and mask {tuple(mask.shape)} must both be (B, T)")
    mask = mask.to(device=values.device, dtype=torch.bool)
    target = returns.to(device=values.device, dtype=values.dtype)
    if target.dim() == 1:
        target = target.unsqueeze(-1).expand_as(values)
    elif tuple(target.shape) != tuple(values.shape):
        raise ValueError(f"returns {tuple(returns.shape)} must be (B,) or {tuple(values.shape)}")
    # where() rather than a multiply: a non-finite value at a padded position must not leak into the sum
    err = torch.where(mask, values - target, torch.zeros((), dtype=values.dtype, device=values.device))
    return (err * err).sum(), int(mask.sum())
