"""ppo.py against float64 references, on CPU: the clipped PPO loss and its gradient w.r.t. the logits, GAE,
whitening, the ramp (alpha and C), the blended OPSD + PPO update and the rho check."""

from __future__ import annotations

import logging
import math

import pytest

torch = pytest.importorskip("torch")

from critic_handoff import losses, ppo  # noqa: E402

B, T, V = 4, 9, 13
LENGTHS = [9, 5, 2, 7]
MASK = torch.arange(T)[None] < torch.tensor(LENGTHS)[:, None]
EPS = 0.2
NAN, INF = float("nan"), float("inf")


def _logp(logits, targets):
    return logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def _batch(seed: int):
    """float64 student and teacher logits, targets, old log-probs and advantages. The old log-probs are the student's
    own, perturbed, so rho = exp(logp_new - logp_old) spreads over about [0.5, 2]: the clip binds on some tokens, on
    both sides, and not on others."""
    g = torch.Generator().manual_seed(seed)
    s = 2 * torch.randn(B, T, V, generator=g, dtype=torch.float64)
    t = 2 * torch.randn(B, T, V, generator=g, dtype=torch.float64)
    targets = torch.randint(0, V, (B, T), generator=g)
    old = _logp(s, targets) + 0.4 * torch.randn(B, T, generator=g, dtype=torch.float64)
    adv = torch.randn(B, T, generator=g, dtype=torch.float64)
    return s, t, targets, old, adv


def ppo_reference(logits, targets, old, adv, mask, eps=EPS):
    """The token-mean PPO loss by its definition, in float64, with autograd through log_softmax."""
    ratio = torch.exp(_logp(logits, targets) - old)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
    return -(surrogate * mask).sum() / mask.sum()


def opsd_reference(student_logits, teacher_logits, mask):
    """Vanilla OPSD's token mean sum_t m_t D_t / N, D_t = KL(p_T || p_S), in float64, with autograd."""
    log_s, log_t = student_logits.log_softmax(-1), teacher_logits.log_softmax(-1)
    D = (log_t.exp() * (log_t - log_s)).sum(-1)
    return (D * mask).sum() / mask.sum()


def binding(logits, targets, old, adv, mask, eps=EPS):
    """Valid tokens where the clip binds: A > 0 and rho > 1 + eps, or A < 0 and rho < 1 - eps."""
    ratio = torch.exp(_logp(logits, targets) - old)
    return mask & (((adv > 0) & (ratio > 1 + eps)) | ((adv < 0) & (ratio < 1 - eps)))


# ------------------------------------------------------------------------------------------- policy loss


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ppo_loss_gradient_wrt_the_logits_matches_float64_autograd(dtype):
    s64, _, targets, old, adv = _batch(0)
    clipped = binding(s64, targets, old, adv, MASK)
    assert 0 < int(clipped.sum()) < int(MASK.sum())  # the clip binds on some tokens and not on others

    s = s64.to(dtype=dtype, copy=True).requires_grad_()
    loss_sum, n, stats = ppo.ppo_policy_loss(ppo.token_logprobs(s, targets), old.to(dtype), adv.to(dtype), MASK, EPS)
    (loss_sum / n).backward()
    ref = s64.clone().requires_grad_()
    loss = ppo_reference(ref, targets, old, adv, MASK)
    loss.backward()

    tol = {"atol": 1e-7, "rtol": 1e-5} if dtype == torch.float32 else {"atol": 1e-12, "rtol": 1e-10}
    torch.testing.assert_close(s.grad.double(), ref.grad, **tol)
    assert n == stats.n_tokens == int(MASK.sum())
    assert stats.loss == pytest.approx(float(loss.detach()), rel=tol["rtol"])
    assert stats.n_clipped == int(clipped.sum()) and stats.clip_frac == int(clipped.sum()) / n
    assert bool((s.grad[~MASK] == 0).all())


@pytest.mark.parametrize("chunk_size", [1, 4, 64])
def test_blended_backward_at_alpha_one_is_the_ppo_gradient(chunk_size):
    s64, _, targets, old, adv = _batch(1)
    s = s64.float().requires_grad_()
    st = ppo.blended_backward(s, MASK, targets, alpha=1.0, clip_eps=EPS, logp_old=old.float(),
                              advantages=adv.float(), chunk_size=chunk_size)
    losses.normalize_grads([s], st.n_tokens)
    ref = s64.clone().requires_grad_()
    loss = ppo_reference(ref, targets, old, adv, MASK)
    loss.backward()
    torch.testing.assert_close(s.grad.double(), ref.grad, atol=1e-7, rtol=1e-5)
    assert st.ppo.loss == pytest.approx(float(loss.detach()), rel=1e-5) and st.n_tokens == int(MASK.sum())
    assert st.D is None and st.sum_D is None  # no teacher pass at alpha = 1
    torch.testing.assert_close(st.logp_new.double(), _logp(s64, targets) * MASK, atol=1e-5, rtol=1e-5)


def test_ppo_micro_batching_is_exact_with_deferred_normalization():
    """Logits from shared weights W: micro-batches (each padded to its own length) accumulate exactly the whole
    batch's gradient and stats, and both equal float64 autograd on the minibatch's token-mean loss."""
    g = torch.Generator().manual_seed(2)
    n_seq, n_pos, hidden = 5, 6, 4
    feats = torch.randn(n_seq, n_pos, hidden, generator=g, dtype=torch.float64)
    targets = torch.randint(0, V, (n_seq, n_pos), generator=g)
    lengths = [6, 2, 5, 1, 3]
    mask = torch.arange(n_pos)[None] < torch.tensor(lengths)[:, None]
    W0 = torch.randn(hidden, V, generator=g, dtype=torch.float64)
    old = _logp(feats @ W0, targets) + 0.4 * torch.randn(n_seq, n_pos, generator=g, dtype=torch.float64)
    adv = torch.randn(n_seq, n_pos, generator=g, dtype=torch.float64)
    assert 0 < int(binding(feats @ W0, targets, old, adv, mask).sum()) < int(mask.sum())

    def accumulate(groups):
        W = W0.clone().requires_grad_()
        total, N = ppo.PPOStats(), 0
        for idx in groups:
            n = max(lengths[i] for i in idx)
            lp = ppo.token_logprobs(feats[idx, :n] @ W, targets[idx, :n])
            loss_sum, n_tok, st = ppo.ppo_policy_loss(lp, old[idx, :n], adv[idx, :n], mask[idx, :n], EPS)
            loss_sum.backward()
            N, total = N + n_tok, total + st
        losses.normalize_grads([W], N)
        return W.grad, total

    whole, s_whole = accumulate([[0, 1, 2, 3, 4]])
    for groups in ([[0, 3], [1, 4], [2]], [[4], [2, 0, 1], [3]], [[i] for i in range(n_seq)]):
        split, s_split = accumulate(groups)
        torch.testing.assert_close(split, whole)
        assert (s_split.n_tokens, s_split.n_clipped) == (s_whole.n_tokens, s_whole.n_clipped)
        for key in ("loss", "clip_frac", "approx_kl", "rho_dev_mean", "rho_dev_max"):
            assert getattr(s_split, key) == pytest.approx(getattr(s_whole, key), rel=1e-12)
    W = W0.clone().requires_grad_()
    ppo_reference(feats @ W, targets, old, adv, mask).backward()
    torch.testing.assert_close(whole, W.grad)


def test_clip_fraction_and_stats_on_a_hand_example():
    """eps = 0.2. Per token, rho and A -> loss -min(rho A, clip(rho) A) and whether the clip binds:
        1.5, +1   -> -min( 1.5,  1.2) = -1.2   binds (rho > 1.2 with A > 0)
        0.5, -1   -> -min(-0.5, -0.8) =  0.8   binds (rho < 0.8 with A < 0)
        1.1, +1   -> -min( 1.1,  1.1) = -1.1   inside [0.8, 1.2]
        0.7, +1   -> -min( 0.7,  0.8) = -0.7   outside the range, but the clip does not bind
        1.3, -1   -> -min(-1.3, -1.2) =  1.3   outside the range, but the clip does not bind
        1.0, 0.5  -> -0.5                      logp_new == logp_old: rho = 1 exactly
    and a masked position holding NaN and inf. clip_frac = 2/6; 4 of the 6 ratios are outside [0.8, 1.2], which is
    not the definition."""
    rho = [1.5, 0.5, 1.1, 0.7, 1.3, 1.0]
    old = torch.tensor([[-2.0, -1.0, -3.0, -0.5, -1.5, -2.5, NAN]], dtype=torch.float64)
    new = old.clone()
    new[0, :5] += torch.log(torch.tensor(rho[:5], dtype=torch.float64))
    new[0, 6] = NAN
    new.requires_grad_()
    adv = torch.tensor([[1.0, -1.0, 1.0, 1.0, -1.0, 0.5, INF]], dtype=torch.float64)
    mask = torch.tensor([[True] * 6 + [False]])

    loss_sum, n, st = ppo.ppo_policy_loss(new, old, adv, mask, 0.2)
    assert n == 6 and st.n_clipped == 2 and st.clip_frac == pytest.approx(2 / 6)
    assert float(loss_sum.detach()) == pytest.approx(-1.2 + 0.8 - 1.1 - 0.7 + 1.3 - 0.5)
    assert st.loss == pytest.approx(float(loss_sum.detach()) / 6)
    assert st.rho_dev_max == pytest.approx(0.5) and st.rho_dev_mean == pytest.approx(1.7 / 6)
    assert st.approx_kl == pytest.approx(sum(r - 1 - math.log(r) for r in rho) / 6)
    loss_sum.backward()
    # d loss_t / d logp_new_t = -rho_t A_t where the clip does not bind; 0 where it binds and at the masked position
    torch.testing.assert_close(new.grad[0], torch.tensor([0.0, 0.0, -1.1, -0.7, 1.3, -0.5, 0.0], dtype=torch.float64))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_rho_is_exactly_one_when_the_log_probs_are_equal(dtype):
    s64, _, targets, _, adv = _batch(3)
    s = s64.to(dtype=dtype, copy=True).requires_grad_()
    old = ppo.token_logprobs(s.detach(), targets)  # the same function on the same logits, in one piece
    st = ppo.blended_backward(s, MASK, targets, alpha=1.0, clip_eps=EPS, logp_old=old, advantages=adv.to(old.dtype),
                              chunk_size=4)
    assert st.ppo.max_rho_dev == 0.0 and st.ppo.sum_rho_dev == 0.0 and st.ppo.sum_approx_kl == 0.0
    assert st.ppo.n_clipped == 0 and torch.equal(st.logp_new[MASK], old[MASK])
    assert ppo.check_rho(st.ppo, 1e-3)["rho_dev_mean"] == 0.0

    lp = ppo.token_logprobs(s64.clone().requires_grad_(), targets)
    _, _, direct = ppo.ppo_policy_loss(lp, lp.detach().clone(), adv, MASK, EPS)
    assert (direct.max_rho_dev, direct.sum_approx_kl, direct.n_clipped) == (0.0, 0.0, 0)
    if dtype == torch.float64:  # rho = 1, nothing clipped: the gradient is -A_t (onehot(y_t) - softmax_t) m_t
        expected = -adv[..., None] * (torch.nn.functional.one_hot(targets, V) - s64.softmax(-1)) * MASK[..., None]
        torch.testing.assert_close(s.grad, expected)


def test_non_finite_values_at_masked_positions_do_not_leak():
    s64, t64, targets, old, adv = _batch(5)
    clean = {}
    for poisoned in (False, True):
        s_in, t_in, old_in, adv_in = s64.clone(), t64.clone(), old.clone(), adv.clone()
        if poisoned:
            s_in[~MASK], t_in[~MASK], old_in[~MASK], adv_in[~MASK] = NAN, INF, NAN, -INF
        for alpha in (1.0, 0.5, 0.0):
            s = s_in.float().requires_grad_()
            st = ppo.blended_backward(s, MASK, targets, alpha=alpha, C=2.0, clip_eps=EPS, teacher_logits=t_in.float(),
                                      logp_old=old_in.float(), advantages=adv_in.float(), chunk_size=3)
            assert bool(torch.isfinite(s.grad).all()) and bool((s.grad[~MASK] == 0).all())
            if st.ppo is not None:
                assert math.isfinite(st.ppo.sum_loss) and math.isfinite(st.ppo.max_rho_dev)
                assert bool(torch.isfinite(st.logp_new).all())
            if st.D is not None:
                assert bool(torch.isfinite(st.D).all()) and math.isfinite(st.sum_D)
            if poisoned:  # the valid positions see exactly what they saw without the poison
                assert torch.equal(s.grad, clean[alpha])
            else:
                clean[alpha] = s.grad


def test_ppo_loss_input_checks():
    lp = torch.zeros(2, 3)
    mask = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="shape"):
        ppo.ppo_policy_loss(lp, torch.zeros(2, 4), lp, mask, EPS)
    with pytest.raises(ValueError, match="shape"):
        ppo.ppo_policy_loss(lp, lp, lp, torch.ones(3, 2, dtype=torch.bool), EPS)
    with pytest.raises(ValueError, match="B, T"):
        ppo.ppo_policy_loss(torch.zeros(6), torch.zeros(6), torch.zeros(6), torch.ones(6, dtype=torch.bool), EPS)
    for eps in (0.0, 1.0, -0.1, True, "0.2", None):
        with pytest.raises(ValueError, match="clip_eps"):
            ppo.ppo_policy_loss(lp, lp, lp, mask, eps)
    with pytest.raises(ValueError, match="chunk_size"):
        ppo.token_logprobs(torch.zeros(1, 2, 3), torch.zeros(1, 2, dtype=torch.long), chunk_size=0)
    assert ppo.PPOStats().loss is None and ppo.PPOStats().rho_dev_max is None
    nan_max = ppo.PPOStats(n_tokens=1, max_rho_dev=NAN) + ppo.PPOStats(n_tokens=1, max_rho_dev=0.1)
    assert math.isnan(nan_max.max_rho_dev)  # a NaN is kept, where Python's max(0.1, nan) would drop it


# ------------------------------------------------------------------------------------------------- GAE


def gae_reference(values, R, lam, gamma=1.0):
    """One sequence, the recursion as specified, with Python floats: r_t = R at the last token only, V after the
    last token = 0, delta_t = r_t + gamma V_{t+1} - V_t, A_t = delta_t + gamma lam A_{t+1}, returns A_t + V_t."""
    n, A, carry = len(values), [0.0] * len(values), 0.0
    for t in reversed(range(n)):
        v_next = values[t + 1] if t + 1 < n else 0.0
        delta = (R if t == n - 1 else 0.0) + gamma * v_next - values[t]
        carry = delta + gamma * lam * carry
        A[t] = carry
    return A, [a + v for a, v in zip(A, values)]


def test_gae_on_hand_computed_examples():
    V = torch.tensor([[0.5, 0.6, 0.4, 0.8]], dtype=torch.float64)
    mask = torch.ones(1, 4, dtype=torch.bool)
    # gamma 1, lambda 0.5, R = 1: delta = [0.6-0.5, 0.4-0.6, 0.8-0.4, 1-0.8] = [0.1, -0.2, 0.4, 0.2]
    # A_3 = 0.2, A_2 = 0.4 + 0.5 * 0.2 = 0.5, A_1 = -0.2 + 0.5 * 0.5 = 0.05, A_0 = 0.1 + 0.5 * 0.05 = 0.125
    A, ret = ppo.gae(V, torch.tensor([1.0], dtype=torch.float64), mask, lam=0.5)
    torch.testing.assert_close(A, torch.tensor([[0.125, 0.05, 0.5, 0.2]], dtype=torch.float64))
    torch.testing.assert_close(ret, torch.tensor([[0.625, 0.65, 0.9, 1.0]], dtype=torch.float64))
    # gamma 0.9, lambda 0.95 (gamma lambda = 0.855), R = 0:
    # delta = [0.9*0.6-0.5, 0.9*0.4-0.6, 0.9*0.8-0.4, 0-0.8] = [0.04, -0.24, 0.32, -0.8]
    # A_3 = -0.8, A_2 = 0.32 - 0.855*0.8 = -0.364, A_1 = -0.24 - 0.855*0.364 = -0.55122,
    # A_0 = 0.04 - 0.855*0.55122 = -0.4312931; returns A + V = [0.0687069, 0.04878, 0.036, 0.0]
    A, ret = ppo.gae(V, torch.tensor([0.0], dtype=torch.float64), mask, lam=0.95, gamma=0.9)
    torch.testing.assert_close(A, torch.tensor([[-0.4312931, -0.55122, -0.364, -0.8]], dtype=torch.float64))
    torch.testing.assert_close(ret, torch.tensor([[0.0687069, 0.04878, 0.036, 0.0]], dtype=torch.float64))


def _ragged(seed: int, lengths):
    g = torch.Generator().manual_seed(seed)
    width = max(lengths)
    values = torch.rand(len(lengths), width, generator=g, dtype=torch.float64)
    mask = torch.arange(width)[None] < torch.tensor(lengths)[:, None]
    rewards = torch.randint(0, 2, (len(lengths),), generator=g).double()
    return values, rewards, mask


@pytest.mark.parametrize("lam,gamma", [(0.95, 1.0), (0.5, 0.9), (0.0, 1.0), (1.0, 1.0), (1.0, 0.8), (0.3, 0.0)])
def test_gae_matches_the_delta_recursion(lam, gamma):
    lengths = [5, 1, 0, 3, 8]
    values, rewards, mask = _ragged(6, lengths)
    A, ret = ppo.gae(values, rewards, mask, lam=lam, gamma=gamma)
    for b, n in enumerate(lengths):
        ref_A, ref_ret = gae_reference(values[b, :n].tolist(), float(rewards[b]), lam, gamma)
        assert A[b, :n].tolist() == pytest.approx(ref_A, abs=1e-12)
        assert ret[b, :n].tolist() == pytest.approx(ref_ret, abs=1e-12)
    assert bool((A[~mask] == 0).all()) and bool((ret[~mask] == 0).all())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gae_lambda_one_gives_R_minus_V_and_returns_R_exactly(dtype):
    values, rewards, mask = _ragged(7, [6, 2, 4])
    values, rewards = values.to(dtype), rewards.to(dtype)
    A, ret = ppo.gae(values, rewards, mask, lam=1.0)
    R = rewards[:, None].expand_as(values)
    assert torch.equal(A[mask], (R - values)[mask]) and torch.equal(ret[mask], R[mask])
    assert A.dtype == ret.dtype == dtype


def test_gae_lambda_zero_gives_the_td_error_exactly():
    values, rewards, mask = _ragged(8, [6, 2, 4])
    A, _ = ppo.gae(values, rewards, mask, lam=0.0, gamma=0.9)
    for b, n in enumerate([6, 2, 4]):
        v = values[b, :n].tolist()
        delta = [((float(rewards[b]) if t == n - 1 else 0.0) + 0.9 * (v[t + 1] if t + 1 < n else 0.0)) - v[t]
                 for t in range(n)]
        assert A[b, :n].tolist() == delta


def test_gae_padding_does_not_change_any_valid_entry():
    """The same sequences alone, right-padded (completions), left-padded, and offset with padding on both sides, with
    NaN in every padded slot: identical valid entries, padded entries exactly 0."""
    lengths = [4, 2, 3, 1]
    g = torch.Generator().manual_seed(9)
    seqs = [torch.rand(n, generator=g, dtype=torch.float64) for n in lengths]
    rewards = torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64)

    def layout(offsets, width):
        values = torch.full((len(seqs), width), NAN, dtype=torch.float64)
        mask = torch.zeros(len(seqs), width, dtype=torch.bool)
        for b, (v, o) in enumerate(zip(seqs, offsets)):
            values[b, o : o + len(v)], mask[b, o : o + len(v)] = v, True
        return values, mask

    for lam, gamma in ((0.95, 1.0), (0.7, 0.9)):
        alone = [ppo.gae(v[None], rewards[b : b + 1], torch.ones(1, len(v), dtype=torch.bool), lam, gamma)
                 for b, v in enumerate(seqs)]
        for offsets, width in (([0, 0, 0, 0], 6), ([2, 4, 3, 5], 6), ([1, 3, 0, 2], 7)):
            values, mask = layout(offsets, width)
            A, ret = ppo.gae(values, rewards, mask, lam, gamma)
            for b, (a1, r1) in enumerate(alone):
                assert torch.equal(A[b][mask[b]], a1[0]) and torch.equal(ret[b][mask[b]], r1[0])
            assert bool((A[~mask] == 0).all()) and bool((ret[~mask] == 0).all())


def test_gae_input_checks():
    values, rewards, mask = _ragged(10, [3, 2])
    for kwargs, match in [({"lam": 1.5}, "lam"), ({"lam": -0.1}, "lam"), ({"lam": True}, "lam"),
                          ({"lam": 0.9, "gamma": 1.1}, "gamma")]:
        with pytest.raises(ValueError, match=match):
            ppo.gae(values, rewards, mask, **kwargs)
    with pytest.raises(ValueError, match="rewards"):
        ppo.gae(values, rewards[:1], mask, 0.95)
    with pytest.raises(ValueError, match="mask"):
        ppo.gae(values, rewards, mask[:, :2], 0.95)


# ------------------------------------------------------------------------------------------- whitening


def test_whiten_uses_the_valid_tokens_of_the_whole_batch_only():
    g = torch.Generator().manual_seed(11)
    adv = 3 * torch.randn(B, T, generator=g, dtype=torch.float64) + 1.5
    adv[~MASK] = NAN
    out = ppo.whiten(adv, MASK, eps=1e-8)
    valid = adv[MASK]
    mean, var = valid.mean(), ((valid - valid.mean()) ** 2).mean()  # population variance over the whole batch
    torch.testing.assert_close(out[MASK], (valid - mean) / torch.sqrt(var + 1e-8))
    assert bool((out[~MASK] == 0).all())
    assert float(out[MASK].mean()) == pytest.approx(0.0, abs=1e-12)
    assert float(out[MASK].std(correction=0)) == pytest.approx(1.0, abs=1e-6)

    # the same values left-padded: the same whitened values; fp32 in, fp32 out
    left = torch.full_like(adv, NAN)
    left_mask = torch.zeros_like(MASK)
    for b, n in enumerate(LENGTHS):
        left[b, T - n :], left_mask[b, T - n :] = adv[b, :n], True
    out_left = ppo.whiten(left.float(), left_mask)
    assert out_left.dtype == torch.float32 and bool((out_left[~left_mask] == 0).all())
    for b, n in enumerate(LENGTHS):
        torch.testing.assert_close(out_left[b, T - n :].double(), out[b, :n], atol=1e-6, rtol=1e-6)


def test_whiten_edge_cases():
    mask = torch.tensor([[True, True, False]])
    assert torch.equal(ppo.whiten(torch.tensor([[0.7, 0.7, NAN]]), mask), torch.zeros(1, 3))  # constant: no signal
    with pytest.raises(ValueError, match="valid token"):
        ppo.whiten(torch.ones(1, 3), torch.zeros(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="eps"):
        ppo.whiten(torch.ones(1, 3), mask, eps=-1.0)


# ------------------------------------------------------------------------------------------------ ramp


def test_ramp_alpha_table():
    K = 50
    table = {51: 0.1, 52: 0.2, 53: 0.3, 54: 0.4, 55: 0.5, 56: 0.6, 57: 0.7, 58: 0.8, 59: 0.9, 60: 1.0, 61: 1.0,
             100: 1.0}
    assert {step: ppo.ramp_alpha(step, K) for step in table} == table
    assert ppo.ramp_alpha(K + 1, K, ramp_steps=1) == 1.0 and ppo.ramp_alpha(K + 5, K, ramp_steps=20) == 0.25


def test_ramp_alpha_is_undefined_up_to_K():
    for step in (50, 49, 0):
        with pytest.raises(ValueError, match="after the fork"):
            ppo.ramp_alpha(step, 50)
    for ramp_steps in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="ramp_steps"):
            ppo.ramp_alpha(51, 50, ramp_steps=ramp_steps)
    with pytest.raises(ValueError, match="step"):
        ppo.ramp_alpha(51.0, 50)


def test_ramp_constant_is_the_ratio_of_medians():
    # even counts: the mean of the middle two, (2 + 3) / 2 = 2.5 and (0.5 + 0.75) / 2 = 0.625
    assert ppo.ramp_constant([4.0, 1.0, 3.0, 2.0], [0.5, 0.25, 1.0, 0.75]) == pytest.approx(2.5 / 0.625)
    assert ppo.ramp_constant([3.0, 9.0, 1.0], [2.0, 1.0, 4.0]) == 1.5  # odd counts: the middle values, 3 / 2
    assert ppo.ramp_constant((0.2,), (0.1,)) == pytest.approx(2.0)


def test_ramp_constant_rejects_empty_zero_and_non_finite_norms():
    good = [1.0, 2.0]
    for ppo_norms, opsd_norms, match in [([], good, "empty"), (good, [], "empty"), ([0.0, 1.0], good, "> 0"),
                                         (good, [1.0, 0.0], "> 0"), ([-1.0, 1.0], good, "> 0"),
                                         ([NAN, 1.0], good, "> 0"), (good, [INF, 1.0], "> 0"),
                                         ([True, 1.0], good, "> 0"), ([1.0, 2.0, 3.0], good, "same minibatches")]:
        with pytest.raises(ValueError, match=match):
            ppo.ramp_constant(ppo_norms, opsd_norms)


# ------------------------------------------------------------------------------------- blended update


def test_blended_gradient_is_the_alpha_C_combination_of_the_two_float64_gradients():
    """(1 - alpha) C grad L_OPSD + alpha grad L_PPO, each computed separately by float64 autograd, against the helper
    over uneven micro-batches (each padded to its own length) with one deferred normalization."""
    g = torch.Generator().manual_seed(12)
    n_seq, n_pos, hidden = 5, 6, 4
    feats = torch.randn(n_seq, n_pos, hidden, generator=g, dtype=torch.float64)
    teacher = 2 * torch.randn(n_seq, n_pos, V, generator=g, dtype=torch.float64)
    targets = torch.randint(0, V, (n_seq, n_pos), generator=g)
    lengths = [6, 2, 5, 1, 3]
    mask = torch.arange(n_pos)[None] < torch.tensor(lengths)[:, None]
    W0 = torch.randn(hidden, V, generator=g, dtype=torch.float64)
    old = _logp(feats @ W0, targets) + 0.4 * torch.randn(n_seq, n_pos, generator=g, dtype=torch.float64)
    adv = torch.randn(n_seq, n_pos, generator=g, dtype=torch.float64)
    assert 0 < int(binding(feats @ W0, targets, old, adv, mask).sum()) < int(mask.sum())

    def grad_of(loss_fn):
        W = W0.clone().requires_grad_()
        loss_fn(feats @ W).backward()
        return W.grad

    g_ppo = grad_of(lambda logits: ppo_reference(logits, targets, old, adv, mask))
    g_opsd = grad_of(lambda logits: opsd_reference(logits, teacher, mask))
    _, _, whole = ppo.ppo_policy_loss(ppo.token_logprobs(feats @ W0, targets), old, adv, mask, EPS)
    for alpha, C in [(0.1, 3.0), (0.5, 0.25), (0.9, 7.5), (1.0, None), (0.0, 2.0)]:
        for groups in ([[0, 1, 2, 3, 4]], [[0, 3], [1, 4], [2]], [[4], [2, 0, 1], [3]]):
            W = W0.clone().requires_grad_()
            N, sum_D, stats = 0, 0.0, ppo.PPOStats()
            for idx in groups:
                n = max(lengths[i] for i in idx)
                st = ppo.blended_backward(feats[idx, :n] @ W, mask[idx, :n], targets[idx, :n], alpha=alpha, C=C,
                                          clip_eps=EPS, teacher_logits=teacher[idx, :n] if alpha < 1 else None,
                                          logp_old=old[idx, :n], advantages=adv[idx, :n], chunk_size=2)
                N += st.n_tokens
                sum_D += st.sum_D or 0.0
                stats = stats + st.ppo if st.ppo is not None else stats
            losses.normalize_grads([W], N)
            expected = (1 - alpha) * (C or 0.0) * g_opsd + alpha * g_ppo
            torch.testing.assert_close(W.grad, expected, atol=1e-7, rtol=1e-5)
            assert N == int(mask.sum())
            if alpha < 1:
                assert sum_D / N == pytest.approx(float(opsd_reference(feats @ W0, teacher, mask)), rel=1e-5)
            if alpha > 0:  # the PPO stats add up across micro-batches to the whole minibatch's
                assert (stats.n_tokens, stats.n_clipped) == (whole.n_tokens, whole.n_clipped)
                assert stats.loss == pytest.approx(whole.loss, rel=1e-12)
                assert stats.approx_kl == pytest.approx(whole.approx_kl, rel=1e-12)


def test_alpha_one_needs_no_teacher(monkeypatch):
    s64, t64, targets, old, adv = _batch(13)
    runs = []
    for teacher in (None, torch.full_like(t64, NAN).float()):  # NaN teacher logits are never read
        s = s64.float().requires_grad_()
        st = ppo.blended_backward(s, MASK, targets, alpha=1.0, clip_eps=EPS, teacher_logits=teacher,
                                  logp_old=old.float(), advantages=adv.float())
        runs.append(s.grad)
        assert st.D is None and st.sum_D is None and st.C is None
    assert torch.equal(runs[0], runs[1])

    def no_teacher_pass(*args, **kwargs):
        raise AssertionError("alpha = 1 must not compute the OPSD term")

    monkeypatch.setattr(losses, "opsd_backward", no_teacher_pass)
    s = s64.float().requires_grad_()
    ppo.blended_backward(s, MASK, targets, alpha=1.0, clip_eps=EPS, logp_old=old.float(), advantages=adv.float())
    assert torch.equal(s.grad, runs[0])
    with pytest.raises(AssertionError, match="must not compute"):
        ppo.blended_backward(s64.float().requires_grad_(), MASK, targets, alpha=0.99, C=1.0, clip_eps=EPS,
                             teacher_logits=t64.float(), logp_old=old.float(), advantages=adv.float())


def test_alpha_zero_is_C_times_the_opsd_gradient():
    s64, t64, targets, _, _ = _batch(14)
    s = s64.clone().requires_grad_()
    st = ppo.blended_backward(s, MASK, targets, alpha=0.0, C=2.5, clip_eps=EPS, teacher_logits=t64, chunk_size=3)
    losses.normalize_grads([s], st.n_tokens)
    direct = s64.clone().requires_grad_()
    o = losses.opsd_backward(direct, t64, MASK, targets, "van", chunk_size=3)
    losses.finalize_grads([direct], "van", o.n_tokens, o.sum_c)
    torch.testing.assert_close(s.grad, 2.5 * direct.grad)
    assert st.ppo is None and st.logp_new is None
    assert torch.equal(st.D, o.D)  # the same per-token D (fp32) ...
    # ... summed in another order: per chunk then as Python floats here, in one float32 D.sum() there. Float32 sums
    # agree to ~1e-7 relative whatever the order (torch 2.15 differs by 1.6e-8); in float64 the equal D sum exactly.
    assert st.sum_D == pytest.approx(o.sum_D, rel=1e-6)
    assert float(st.D.double().sum()) == float(o.D.double().sum())


def test_blended_backward_input_checks():
    s64, t64, targets, old, adv = _batch(15)

    def call(**kwargs):
        args = {"alpha": 0.5, "C": 1.0, "clip_eps": EPS, "teacher_logits": t64, "logp_old": old, "advantages": adv}
        ppo.blended_backward(kwargs.pop("logits", s64.clone().requires_grad_()), MASK, targets, **{**args, **kwargs})

    for kwargs, match in [({"alpha": 1.5}, "alpha"), ({"alpha": -0.1}, "alpha"), ({"alpha": True}, "alpha"),
                          ({"C": None}, "ramp constant"), ({"C": 0.0}, "ramp constant"), ({"C": INF}, "ramp constant"),
                          ({"teacher_logits": None}, "teacher_logits"), ({"teacher_logits": t64[:, :3]}, "match"),
                          ({"logp_old": None}, "logp_old"), ({"advantages": None}, "advantages"),
                          ({"advantages": adv[:, :3]}, "shape"), ({"chunk_size": 0}, "chunk_size"),
                          ({"logits": s64}, "require grad")]:
        with pytest.raises(ValueError, match=match):
            call(**kwargs)
    call(alpha=0.0, logp_old=None, advantages=None)  # alpha = 0: no PPO inputs needed
    call(alpha=1.0, C=None, teacher_logits=None)  # alpha = 1: neither C nor the teacher


def test_bf16_logits_get_a_bf16_gradient_from_fp32_math():
    s64, t64, targets, old, adv = _batch(16)
    s = s64.bfloat16().requires_grad_()
    st = ppo.blended_backward(s, MASK, targets, alpha=0.3, C=1.7, clip_eps=EPS, teacher_logits=t64.bfloat16(),
                              logp_old=old.float(), advantages=adv.float(), chunk_size=4)
    losses.normalize_grads([s], st.n_tokens)
    assert s.grad.dtype == torch.bfloat16 and st.D.dtype == torch.float32 and st.logp_new.dtype == torch.float32
    ref = s64.bfloat16().double().requires_grad_()  # fp32 math on the bf16 values, rounded to bf16 once
    expected = 0.7 * 1.7 * torch.autograd.grad(opsd_reference(ref, t64.bfloat16().double(), MASK), ref)[0]
    expected += 0.3 * torch.autograd.grad(ppo_reference(ref, targets, old.float().double(), adv.float().double(),
                                                        MASK), ref)[0]
    torch.testing.assert_close(s.grad.double(), expected, atol=1e-4, rtol=1e-2)


# ------------------------------------------------------------------------------------------- rho check


def test_check_rho_passes_below_the_tolerance_and_logs_the_max(caplog):
    stats = ppo.PPOStats(n_tokens=4, sum_rho_dev=4 * 2e-4, max_rho_dev=9e-4)
    with caplog.at_level(logging.INFO, logger="phaseB"):
        out = ppo.check_rho(stats, 1e-3)
    assert out == {"rho_dev_mean": pytest.approx(2e-4), "rho_dev_max": 9e-4, "n_tokens": 4}
    assert "max 0.0009" in caplog.text


def test_check_rho_raises_from_the_tolerance_up():
    for stats in (ppo.PPOStats(n_tokens=2, sum_rho_dev=2e-3, max_rho_dev=1.5e-3),  # mean exactly 1e-3: not < tol
                  ppo.PPOStats(n_tokens=1, sum_rho_dev=0.5, max_rho_dev=0.5),
                  ppo.PPOStats(n_tokens=1, sum_rho_dev=NAN, max_rho_dev=NAN), ppo.PPOStats()):
        with pytest.raises(ppo.RhoCheckError):
            ppo.check_rho(stats, 1e-3)
    for tol in (0.0, -1.0, NAN, None):
        with pytest.raises(ValueError, match="tol"):
            ppo.check_rho(ppo.PPOStats(n_tokens=1), tol)


def test_check_rho_on_the_real_path():
    """Old log-probs from the same logits pass; from a perturbed policy they fail (mean |rho - 1| ~ 0.3)."""
    s64, _, targets, old, adv = _batch(17)
    exact = ppo.token_logprobs(s64, targets)
    passed = ppo.blended_backward(s64.clone().requires_grad_(), MASK, targets, alpha=1.0, clip_eps=EPS,
                                  logp_old=exact, advantages=adv)
    assert ppo.check_rho(passed.ppo, 1e-3)["rho_dev_max"] == 0.0
    failed = ppo.blended_backward(s64.clone().requires_grad_(), MASK, targets, alpha=1.0, clip_eps=EPS,
                                  logp_old=old, advantages=adv)
    with pytest.raises(ppo.RhoCheckError, match="mean"):
        ppo.check_rho(failed.ppo, 1e-3)


# ------------------------------------------------------------------------------------------------ entropy


@pytest.mark.parametrize("chunk_size", [None, 1, 4, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_token_entropy_matches_a_float64_reference_and_ignores_padding(dtype, chunk_size):
    s64, _, _, _, _ = _batch(23)
    logits = s64.to(dtype)
    poisoned = torch.where(MASK.unsqueeze(-1), logits, torch.full((), NAN, dtype=dtype))  # padding: NaN logits
    H = ppo.token_entropy(poisoned, MASK, chunk_size)
    logp = logits.double().log_softmax(-1)  # the same (rounded) logits, float64
    reference = torch.where(MASK, -(logp.exp() * logp).sum(-1), torch.zeros((), dtype=torch.float64))
    assert H.dtype == torch.float32 and not H.requires_grad
    torch.testing.assert_close(H.double(), reference, rtol=1e-5, atol=1e-6)
    assert bool((H[~MASK] == 0).all()) and bool((H[MASK] > 0).all())
    # a -inf logit (probability 0) adds nothing; a uniform distribution over V tokens has entropy log V
    banned = logits.clone()
    banned[..., 0] = -INF
    logp_b = logits[..., 1:].double().log_softmax(-1)
    expected = torch.where(MASK, -(logp_b.exp() * logp_b).sum(-1), torch.zeros((), dtype=torch.float64))
    torch.testing.assert_close(ppo.token_entropy(banned, MASK, chunk_size).double(), expected, rtol=1e-5, atol=1e-6)
    flat = ppo.token_entropy(torch.zeros(B, T, V, dtype=dtype), MASK, chunk_size)
    torch.testing.assert_close(flat[MASK], torch.full_like(flat[MASK], math.log(V)))


def test_token_entropy_of_float64_logits_is_float64_and_a_nan_at_a_valid_position_stays():
    s64, _, _, _, _ = _batch(29)
    H = ppo.token_entropy(s64, MASK)
    assert H.dtype == torch.float64
    bad = s64.clone()
    bad[0, 0, 3] = NAN
    assert math.isnan(float(ppo.token_entropy(bad, MASK)[0, 0]))
    with pytest.raises(ValueError, match="mask"):
        ppo.token_entropy(s64, MASK[:, :3])
    with pytest.raises(ValueError, match="chunk_size"):
        ppo.token_entropy(s64, MASK, chunk_size=0)
