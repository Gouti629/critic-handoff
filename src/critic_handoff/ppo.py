"""Phase B's PPO math as pure functions (no model, no files), each tested against a float64 reference in
tests/test_ppo.py. The trainer (train_ppo.py) puts them together.

Per-token tensors are (B, T) over completion positions, aligned like scoring.completion_logits and
critic.ValueModel.values (column t <-> completion token t), with a (B, T) bool mask that is True on completion
tokens. Masked positions are selected away with torch.where, never multiplied by 0, so a non-finite value there (a
padded logit, the critic's value of padding) changes nothing.

ppo_policy_loss   rho_t = exp(logp_new_t - logp_old_t),  loss_t = -min(rho_t A_t, clip(rho_t, 1 - eps, 1 + eps) A_t).
                  Returns sum_t m_t loss_t (un-normalized) and N = sum_t m_t: the minibatch's loss is the sum over its
                  micro-batches divided by their total N once (deferred normalization, as losses.value_loss), so it is
                  exact however the minibatch is split.
gae               Per sequence: the reward R at its last valid token only, V = 0 after it (terminal, a truncated
                  completion too), delta_t = r_t + gamma V_{t+1} - V_t, A_t = delta_t + gamma lambda A_{t+1}; the
                  returns-to-go are A_t + V_t. lambda = 1 gives A_t = R - V_t and returns R (gamma = 1); lambda = 0
                  gives delta_t.
whiten            (A - mean) / sqrt(var + eps), mean and population variance over the valid tokens of the whole batch.
ramp_alpha        alpha = min(1, (step - K) / ramp_steps), step = the policy step after the update (> K).
ramp_constant     C = median(||grad L_PPO||) / median(||grad L_OPSD||) over per-minibatch gradient norms.
blended_backward  One micro-batch of the minibatch gradient (1 - alpha) C grad L_OPSD + alpha grad L_PPO: L_OPSD the
                  vanilla (van) OPSD token mean (closed form, losses.opsd_backward), L_PPO the PPO token mean
                  (autograd). Both are means over the same valid tokens, so one deferred normalization serves both.
check_rho         The first minibatch of every step's first epoch is scored by the policy that produced the old
                  log-probs: mean |rho - 1| over its valid tokens must be < tol, or RhoCheckError.
token_entropy     H_t = -sum_v p log p of the policy at each valid position, fp32, chunked, no grad (the metrics'
                  entropy, from the logits the reference pass already computes).
"""

from __future__ import annotations

import logging
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from critic_handoff import losses

logger = logging.getLogger("phaseB")


class RhoCheckError(RuntimeError):
    """check_rho failed: the policy being trained does not reproduce the old log-probs of the rollouts it is
    trained on (a stale or wrong adapter, other weights, a forward pass that differs)."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    """fp32 math for bf16, fp16 and fp32 inputs; float64 for float64 ones (the tests' references)."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def _nan_max(a: float, b: float) -> float:
    """max() that keeps a NaN: Python's max(0.0, nan) is 0.0."""
    return math.nan if math.isnan(a) or math.isnan(b) else max(a, b)


def _check_2d(shape: tuple, **tensors) -> None:
    for name, x in tensors.items():
        if tuple(x.shape) != tuple(shape):
            raise ValueError(f"{name} has shape {tuple(x.shape)}, expected {tuple(shape)}")


def token_logprobs(logits: torch.Tensor, targets: torch.Tensor, chunk_size: int | None = None) -> torch.Tensor:
    """log p(y_t) = log_softmax(logits_t)[y_t], (B, T), differentiable; fp32 math (float64 for float64 logits).

    logits: (B, T, V), row t predicting completion token t (scoring.completion_logits). With ``chunk_size``, the
    log_softmax runs on that many positions at a time (under no_grad this bounds the fp32 memory; with grad,
    autograd keeps every chunk's output anyway). Masked positions hold whatever their logits give: mask them.
    """
    if logits.dim() != 3 or tuple(targets.shape) != tuple(logits.shape[:2]):
        raise ValueError(f"logits {tuple(logits.shape)} must be (B, T, V) and targets {tuple(targets.shape)} (B, T)")
    if chunk_size is not None and not (_is_int(chunk_size) and chunk_size >= 1):
        raise ValueError(f"chunk_size must be None or an integer >= 1, got {chunk_size!r}")
    work = _work_dtype(logits.dtype)
    idx = targets.to(device=logits.device, dtype=torch.long).unsqueeze(-1)
    T = logits.shape[1]
    step = chunk_size or max(T, 1)
    parts = [torch.log_softmax(logits[:, s : s + step].to(work), dim=-1).gather(-1, idx[:, s : s + step]).squeeze(-1)
             for s in range(0, T, step)]
    return torch.cat(parts, dim=1) if parts else logits.new_zeros(tuple(logits.shape[:2]), dtype=work)


def token_entropy(logits: torch.Tensor, mask: torch.Tensor, chunk_size: int | None = None) -> torch.Tensor:
    """H_t = -sum_v p_t(v) log p_t(v) of the softmax at each position, (B, T), 0 where ``mask`` is False; no grad,
    fp32 math (float64 for float64 logits), ``chunk_size`` positions at a time (it bounds the fp32 copy of the
    logits). Masked positions are selected away with torch.where: a non-finite logit of padding changes nothing. A
    -inf logit (p = 0) adds 0; a NaN at a valid position stays NaN."""
    if logits.dim() != 3 or tuple(mask.shape) != tuple(logits.shape[:2]):
        raise ValueError(f"logits {tuple(logits.shape)} must be (B, T, V) and mask {tuple(mask.shape)} (B, T)")
    if chunk_size is not None and not (_is_int(chunk_size) and chunk_size >= 1):
        raise ValueError(f"chunk_size must be None or an integer >= 1, got {chunk_size!r}")
    work = _work_dtype(logits.dtype)
    T = logits.shape[1]
    step = chunk_size or max(T, 1)
    parts = []
    with torch.no_grad():
        zero = torch.zeros((), dtype=work, device=logits.device)
        for s in range(0, T, step):
            logp = torch.log_softmax(logits[:, s : s + step].to(work), dim=-1)
            parts.append(-torch.where(torch.isneginf(logp), zero, logp.exp() * logp).sum(-1))
            del logp
        H = torch.cat(parts, dim=1) if parts else logits.new_zeros(tuple(logits.shape[:2]), dtype=work)
        return torch.where(mask.to(device=H.device, dtype=torch.bool), H, zero)


# ------------------------------------------------------------------------------------------- policy loss


@dataclass
class PPOStats:
    """Sums over the valid tokens of one micro-batch (detached). Add them across micro-batches with ``+``; the
    properties give the minibatch's means (None without tokens)."""

    n_tokens: int = 0
    n_clipped: int = 0  # tokens where the clipped term is strictly the smaller one: the clip binds, gradient 0
    sum_loss: float = 0.0  # sum_t loss_t
    sum_approx_kl: float = 0.0  # sum_t (rho_t - 1) - log rho_t: per token >= 0, an estimate of KL(pi_old || pi_new)
    sum_rho_dev: float = 0.0  # sum_t |rho_t - 1|
    max_rho_dev: float = 0.0  # max_t |rho_t - 1| (NaN if any is NaN; 0 without tokens)

    def __add__(self, other: PPOStats) -> PPOStats:
        return PPOStats(n_tokens=self.n_tokens + other.n_tokens, n_clipped=self.n_clipped + other.n_clipped,
                        sum_loss=self.sum_loss + other.sum_loss,
                        sum_approx_kl=self.sum_approx_kl + other.sum_approx_kl,
                        sum_rho_dev=self.sum_rho_dev + other.sum_rho_dev,
                        max_rho_dev=_nan_max(self.max_rho_dev, other.max_rho_dev))

    def _mean(self, total: float) -> float | None:
        return total / self.n_tokens if self.n_tokens else None

    @property
    def loss(self) -> float | None:
        """The PPO token-mean loss."""
        return self._mean(self.sum_loss)

    @property
    def clip_frac(self) -> float | None:
        """Share of valid tokens where the clip binds (A > 0 and rho > 1 + eps, or A < 0 and rho < 1 - eps)."""
        return self._mean(self.n_clipped)

    @property
    def approx_kl(self) -> float | None:
        """mean_t (rho_t - 1) - log rho_t: approx KL to pi_old."""
        return self._mean(self.sum_approx_kl)

    @property
    def rho_dev_mean(self) -> float | None:
        """mean_t |rho_t - 1|."""
        return self._mean(self.sum_rho_dev)

    @property
    def rho_dev_max(self) -> float | None:
        return self.max_rho_dev if self.n_tokens else None

    def summary(self) -> dict:
        return {"loss_ppo": self.loss, "clip_frac": self.clip_frac, "approx_kl": self.approx_kl,
                "rho_dev_mean": self.rho_dev_mean, "rho_dev_max": self.rho_dev_max, "n_tokens": self.n_tokens}


def ppo_policy_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor,
                    clip_eps: float) -> tuple[torch.Tensor, int, PPOStats]:
    """The clipped surrogate, un-normalized: (sum_t m_t loss_t, N = sum_t m_t, stats).

        rho_t = exp(logp_new_t - logp_old_t),   loss_t = -min(rho_t A_t, clip(rho_t, 1 - eps, 1 + eps) A_t)

    logp_new: (B, T) log pi_theta(y_t), part of the autograd graph (token_logprobs). logp_old: (B, T) the same
    tokens under the policy that sampled them, no graph. advantages: (B, T) A_t, no graph. mask: (B, T) bool.
    clip_eps: eps in (0, 1).

    The loss is the sum / N with N the valid tokens of the whole optimizer minibatch: call ``.backward()`` on each
    micro-batch's sum (or let blended_backward do it), then divide the gradients by the minibatch's N once.
    Masked positions get rho = 1, A = 0 and loss 0 through torch.where, so a non-finite value there neither reaches
    the sum nor the gradient. The stats are float64, from the same rho as the loss: n_clipped counts the tokens
    where the clipped term is strictly smaller (where the clip binds and the token's gradient is 0).
    """
    if logp_new.dim() != 2:
        raise ValueError(f"logp_new must be (B, T), got {tuple(logp_new.shape)}")
    _check_2d(logp_new.shape, logp_old=logp_old, advantages=advantages, mask=mask)
    if not (_is_number(clip_eps) and 0 < clip_eps < 1):
        raise ValueError(f"clip_eps must be a number in (0, 1), got {clip_eps!r}")
    device, dtype = logp_new.device, logp_new.dtype
    mask = mask.to(device=device, dtype=torch.bool)
    zero = torch.zeros((), dtype=dtype, device=device)
    log_ratio = torch.where(mask, logp_new - logp_old.to(device=device, dtype=dtype), zero)
    ratio = torch.exp(log_ratio)
    adv = torch.where(mask, advantages.to(device=device, dtype=dtype), zero)
    unclipped = ratio * adv
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    per_token = torch.where(mask, -torch.minimum(unclipped, clipped), zero)
    loss_sum = per_token.sum()
    with torch.no_grad():
        n_tokens = int(mask.sum())
        x = log_ratio.detach()[mask].double()
        dev = torch.expm1(x)  # rho - 1, accurate near rho = 1 (exactly 0 where logp_new == logp_old)
        stats = PPOStats(n_tokens=n_tokens, n_clipped=int(((clipped < unclipped) & mask).sum()),
                         sum_loss=float(loss_sum.detach().double()), sum_approx_kl=float((dev - x).sum()),
                         sum_rho_dev=float(dev.abs().sum()), max_rho_dev=float(dev.abs().max()) if n_tokens else 0.0)
    return loss_sum, n_tokens, stats


# --------------------------------------------------------------------------------------- advantages


def gae(values: torch.Tensor, rewards: torch.Tensor, mask: torch.Tensor, lam: float,
        gamma: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(advantages, returns-to-go), (B, T) each in values' dtype, 0 where masked.

    Per sequence, over its valid positions in order (left- or right-padded alike): the reward R = rewards[b] at the
    last valid token only, V = 0 after it (terminal, also for a truncated completion: no bootstrap), and

        delta_t = r_t + gamma V_{t+1} - V_t,   A_t = delta_t + gamma lambda A_{t+1},   returns_t = A_t + V_t.

    Computed in float64 as the lambda-return G_t = r_t + gamma ((1 - lambda) V_{t+1} + lambda G_{t+1}) (G = 0 after
    the last token), A_t = G_t - V_t: the same recursion rearranged (the tests check it against the delta form), but
    exact at the ends: lambda = 1 and gamma = 1 give returns R and A_t = R - V_t exactly, lambda = 0 gives
    A_t = delta_t exactly. values: (B, T) V(s_t) (critic.ValueModel.values); rewards: (B,); mask: (B, T) bool.
    """
    if values.dim() != 2:
        raise ValueError(f"values must be (B, T), got {tuple(values.shape)}")
    _check_2d(values.shape, mask=mask)
    if tuple(rewards.shape) != (values.shape[0],):
        raise ValueError(f"rewards must be ({values.shape[0]},), got {tuple(rewards.shape)}")
    for name, x in (("lam", lam), ("gamma", gamma)):
        if not (_is_number(x) and 0 <= x <= 1):
            raise ValueError(f"{name} must be a number in [0, 1], got {x!r}")
    device = values.device
    V = values.detach().to(torch.float64)
    R = rewards.detach().to(device=device, dtype=torch.float64)
    m = mask.to(device=device, dtype=torch.bool)
    B, T = V.shape
    adv = torch.zeros((B, T), dtype=torch.float64, device=device)
    ret = torch.zeros_like(adv)
    zero = torch.zeros((), dtype=torch.float64, device=device)
    next_v = torch.zeros(B, dtype=torch.float64, device=device)  # V after the position: 0 past the last valid token
    next_g = torch.zeros_like(next_v)  # the lambda-return after it
    seen = torch.zeros(B, dtype=torch.bool, device=device)  # a valid token was met, scanning from the end
    for t in range(T - 1, -1, -1):
        valid = m[:, t]
        r = torch.where(valid & ~seen, R, zero)  # R at the last valid token only
        g = r + gamma * ((1.0 - lam) * next_v + lam * next_g)
        v = V[:, t]
        ret[:, t] = torch.where(valid, g, zero)
        adv[:, t] = torch.where(valid, g - v, zero)
        next_v = torch.where(valid, v, next_v)
        next_g = torch.where(valid, g, next_g)
        seen = seen | valid
    dtype = values.dtype if values.dtype.is_floating_point else torch.float32
    return adv.to(dtype), ret.to(dtype)


def whiten(adv: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """(A - mean) / sqrt(var + eps) with the mean and population variance over the valid tokens of the whole batch
    (float64); masked entries are 0. Same dtype as ``adv``. Refuses a batch without valid tokens."""
    if adv.dim() != 2:
        raise ValueError(f"adv must be (B, T), got {tuple(adv.shape)}")
    _check_2d(adv.shape, mask=mask)
    if not (_is_number(eps) and eps >= 0):
        raise ValueError(f"eps must be a number >= 0, got {eps!r}")
    m = mask.to(device=adv.device, dtype=torch.bool)
    x = adv.detach().to(torch.float64)
    valid = x[m]
    if valid.numel() == 0:
        raise ValueError("cannot whiten advantages without a valid token")
    mean = valid.mean()
    var = (valid - mean).square().mean()
    out = torch.where(m, (x - mean) / torch.sqrt(var + eps), torch.zeros((), dtype=torch.float64, device=adv.device))
    return out.to(adv.dtype)


# ----------------------------------------------------------------------------------------------- ramp


def ramp_alpha(step: int, K: int, ramp_steps: int = 10) -> float:
    """alpha = min(1, (step - K) / ramp_steps) for the update that produces policy ``step`` (the step AFTER the
    update): K+1 -> 1/ramp_steps, ..., K+ramp_steps -> 1, and 1 after. Raises for step <= K."""
    for name, value in (("step", step), ("K", K), ("ramp_steps", ramp_steps)):
        if not _is_int(value):
            raise ValueError(f"{name} must be an integer, got {value!r}")
    if ramp_steps < 1:
        raise ValueError(f"ramp_steps must be >= 1, got {ramp_steps}")
    if step <= K:
        raise ValueError(f"policy step {step} is not after the fork K={K}: alpha is defined for steps K+1, K+2, ...")
    return min(1.0, (step - K) / ramp_steps)


def ramp_constant(ppo_norms: Sequence[float], opsd_norms: Sequence[float]) -> float:
    """C = median(ppo_norms) / median(opsd_norms): per-minibatch gradient norms of the token-mean PPO and OPSD losses
    on the same minibatches, so that C grad L_OPSD has the PPO gradient's scale. Both lists must be non-empty, of the
    same length, and hold finite numbers > 0."""
    lists = {"ppo_norms": list(ppo_norms), "opsd_norms": list(opsd_norms)}
    for name, norms in lists.items():
        if not norms:
            raise ValueError(f"{name} is empty")
        bad = [x for x in norms if not (_is_number(x) and math.isfinite(x) and x > 0)]
        if bad:
            raise ValueError(f"{name} must hold finite gradient norms > 0, got {bad[:3]}")
    if len(lists["ppo_norms"]) != len(lists["opsd_norms"]):
        raise ValueError(f"{len(lists['ppo_norms'])} PPO norms but {len(lists['opsd_norms'])} OPSD norms: measure both "
                         "on the same minibatches")
    return float(statistics.median(lists["ppo_norms"]) / statistics.median(lists["opsd_norms"]))


# ------------------------------------------------------------------------------------ blended update


@dataclass
class BlendStats:
    """One micro-batch of blended_backward. Per-token tensors are (B, T), detached, 0 where masked."""

    alpha: float
    C: float | None
    n_tokens: int  # valid positions: sum of the mask
    ppo: PPOStats | None  # the PPO term's stats; None when alpha == 0
    sum_D: float | None  # sum_t m_t D_t of the OPSD term; None when alpha == 1 (no teacher)
    D: torch.Tensor | None  # D_t = KL(p_T || p_S), fp32; None when alpha == 1
    logp_new: torch.Tensor | None  # log pi_theta(y_t) as the PPO term scored it; None when alpha == 0


def blended_backward(student_logits: torch.Tensor, mask: torch.Tensor, targets: torch.Tensor, *, alpha: float,
                     clip_eps: float, C: float | None = None, teacher_logits: torch.Tensor | None = None,
                     logp_old: torch.Tensor | None = None, advantages: torch.Tensor | None = None,
                     chunk_size: int = 64) -> BlendStats:
    """Accumulate one micro-batch of the blended policy gradient, un-normalized, into the parameters behind
    ``student_logits``:

        (1 - alpha) C sum_t m_t dD_t/dtheta + alpha sum_t m_t dloss_t/dtheta

    D_t is vanilla OPSD (losses.opsd_backward, arm van: closed form, teacher_logits from the adapter-off teacher
    pass) and loss_t the PPO loss (ppo_policy_loss, autograd). After the minibatch's last micro-batch, divide the
    gradients once by its valid tokens (losses.normalize_grads(params, sum of n_tokens)): the result is exactly
    (1 - alpha) C grad L_OPSD + alpha grad L_PPO with both losses token means over the minibatch, however it was
    split into micro-batches.

    The logits are processed in chunks of ``chunk_size`` positions. Each chunk is detached into a leaf in fp32 (float64
    for float64 logits): opsd_backward leaves the OPSD gradient in the leaf's .grad, autograd gives the PPO
    gradient w.r.t. the same leaf, and the two are combined in that precision, masked with torch.where (a
    non-finite logit at a padded position cannot leak) and cast to the logits' dtype once. student_logits.backward
    then runs once for the micro-batch.

    alpha in [0, 1]. alpha == 1: no OPSD term; teacher_logits is not needed and never read (pass None). alpha == 0:
    no PPO term; logp_old and advantages are not needed. C, a finite number > 0, is needed while alpha < 1.
    """
    if not (_is_number(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be a number in [0, 1], got {alpha!r}")
    use_opsd, use_ppo = alpha < 1.0, alpha > 0.0
    if use_opsd and not (_is_number(C) and math.isfinite(C) and C > 0):
        raise ValueError(f"alpha={alpha} < 1 needs the ramp constant C, a finite number > 0; got {C!r}")
    if student_logits.dim() != 3:
        raise ValueError(f"student_logits must be (B, T, V), got {tuple(student_logits.shape)}")
    B, T, _ = student_logits.shape
    _check_2d((B, T), mask=mask, targets=targets)
    if not student_logits.requires_grad:
        raise ValueError("student_logits does not require grad: run the student forward with grad enabled")
    if not (_is_int(chunk_size) and chunk_size >= 1):
        raise ValueError(f"chunk_size must be an integer >= 1, got {chunk_size!r}")
    if use_opsd:
        if teacher_logits is None:
            raise ValueError(f"alpha={alpha} < 1 needs teacher_logits for the OPSD term")
        if tuple(teacher_logits.shape) != tuple(student_logits.shape):
            raise ValueError(f"teacher_logits {tuple(teacher_logits.shape)} must match student_logits "
                             f"{tuple(student_logits.shape)}")
    if use_ppo:
        if logp_old is None or advantages is None:
            raise ValueError(f"alpha={alpha} > 0 needs logp_old and advantages for the PPO term")
        _check_2d((B, T), logp_old=logp_old, advantages=advantages)

    device = student_logits.device
    mask = mask.to(device=device, dtype=torch.bool)
    targets = targets.to(device=device, dtype=torch.long)
    work = _work_dtype(student_logits.dtype)
    grad = torch.zeros_like(student_logits, requires_grad=False)
    D = torch.zeros((B, T), dtype=torch.float32, device=device) if use_opsd else None
    logp_new = torch.zeros((B, T), dtype=work, device=device) if use_ppo else None
    ppo_stats = PPOStats() if use_ppo else None
    sum_D = 0.0 if use_opsd else None
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        m = mask[:, start:end]
        leaf = student_logits[:, start:end].detach().to(dtype=work, copy=True).requires_grad_()
        g = torch.zeros_like(leaf)
        if use_opsd:
            o = losses.opsd_backward(leaf, teacher_logits[:, start:end], m, targets[:, start:end], "van",
                                     chunk_size=end - start)
            g.add_(leaf.grad, alpha=(1.0 - alpha) * C)
            leaf.grad = None
            D[:, start:end] = o.D
            sum_D += o.sum_D
            del o
        if use_ppo:
            lp = token_logprobs(leaf, targets[:, start:end])
            loss_sum, _, st = ppo_policy_loss(lp, logp_old[:, start:end], advantages[:, start:end], m, clip_eps)
            (g_ppo,) = torch.autograd.grad(loss_sum, leaf)
            g.add_(g_ppo, alpha=alpha)
            logp_new[:, start:end] = torch.where(m, lp.detach(), torch.zeros((), dtype=work, device=device))
            ppo_stats = ppo_stats + st
            del lp, loss_sum, g_ppo
        # where() rather than a multiply: a non-finite logit at a padded position must not leak into the gradient
        grad[:, start:end] = torch.where(m.unsqueeze(-1), g, torch.zeros((), dtype=work, device=device)).to(grad.dtype)
        del leaf, g
    student_logits.backward(grad)
    del grad
    return BlendStats(alpha=float(alpha), C=float(C) if C is not None else None, n_tokens=int(mask.sum()),
                      ppo=ppo_stats, sum_D=sum_D, D=D, logp_new=logp_new)


# ------------------------------------------------------------------------------------------ rho check


def check_rho(rho_stats: PPOStats, tol: float) -> dict:
    """The first minibatch of a step's first epoch: mean |rho - 1| over its valid tokens must be < ``tol``. Logs the
    mean and the max; returns them. Raises RhoCheckError otherwise (and on no tokens or a non-finite mean)."""
    if not (_is_number(tol) and math.isfinite(tol) and tol > 0):
        raise ValueError(f"tol must be a finite number > 0, got {tol!r}")
    mean, worst, n = rho_stats.rho_dev_mean, rho_stats.rho_dev_max, rho_stats.n_tokens
    if mean is None:
        raise RhoCheckError("rho check: the first minibatch has no valid tokens")
    logger.info("rho check: mean |rho - 1| %.3g, max %.3g over %d tokens (tolerance %.3g)", mean, worst, n, tol)
    if not (math.isfinite(mean) and mean < tol):
        raise RhoCheckError(f"rho check failed on the first minibatch of the first epoch: mean |rho - 1| = {mean:.4g} "
                            f"(max {worst:.4g}) over {n} tokens, tolerance {tol:g}. The policy being trained does not "
                            "reproduce the old log-probs of its own rollouts.")
    return {"rho_dev_mean": mean, "rho_dev_max": worst, "n_tokens": n}
