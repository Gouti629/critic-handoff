"""losses.opsd_backward + finalize_grads against a float64 autograd reference (the OPSD port check, on CPU)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from critic_handoff import losses  # noqa: E402

B, T, V = 3, 7, 11
MASK = torch.tensor([[1] * 7, [1] * 4 + [0] * 3, [1] * 2 + [0] * 5], dtype=torch.bool)


def _batch(seed: int):
    g = torch.Generator().manual_seed(seed)
    s = 2 * torch.randn(B, T, V, generator=g, dtype=torch.float64)
    t = 2 * torch.randn(B, T, V, generator=g, dtype=torch.float64)
    return s, t, torch.randint(0, V, (B, T), generator=g)


def reference(student_logits, teacher_logits, mask, arm, tau=None):
    """The loss by its definition, in float64, with autograd through log_softmax (no closed form).

    van: sum_t m_t D_t / N.   sq: sum_t m_t w_t D_t / N with w_t = sg(D_t) / mean_valid(sg(D)).
    sq capped (tau): sum_t m_t c_t D_t / sum_t m_t c_t with c_t = min(sg(D_t), tau).
    """
    log_s, log_t = student_logits.log_softmax(-1), teacher_logits.log_softmax(-1)
    D = (log_t.exp() * (log_t - log_s)).sum(-1) * mask
    N = mask.sum()
    if arm == "van":
        return D.sum() / N, D
    if tau is not None:
        c = D.detach().clamp(max=tau) * mask
        return (c * D).sum() / c.sum(), D
    w = D.detach() / (D.detach().sum() / N)
    return (w * D).sum() / N, D


@pytest.mark.parametrize("arm", losses.ARMS)
@pytest.mark.parametrize("chunk_size", [1, 3, 64])
def test_per_token_stats_match_the_float64_reference(arm, chunk_size):
    s64, t64, targets = _batch(0)
    s = s64.float().requires_grad_()
    stats = losses.opsd_backward(s, t64.float(), MASK, targets, arm, chunk_size=chunk_size)
    _, D_ref = reference(s64, t64, MASK, arm)
    torch.testing.assert_close(stats.D.double(), D_ref, atol=1e-5, rtol=1e-5)
    assert stats.D.dtype == torch.float32 and not stats.D.requires_grad
    assert stats.n_tokens == int(MASK.sum())
    assert stats.sum_D == pytest.approx(float(D_ref.sum()), rel=1e-5)
    expected_cD = D_ref.sum() if arm == "van" else (D_ref * D_ref).sum()
    assert stats.sum_cD == pytest.approx(float(expected_cD), rel=1e-5)


def test_sampled_token_log_probs_match_log_softmax_gather():
    s64, t64, targets = _batch(1)
    s, t = s64.float().requires_grad_(), t64.float()
    stats = losses.opsd_backward(s, t, MASK, targets, "van", chunk_size=2)
    idx = targets.unsqueeze(-1)
    expected_s = s.detach().log_softmax(-1).gather(-1, idx).squeeze(-1) * MASK
    expected_t = t.log_softmax(-1).gather(-1, idx).squeeze(-1) * MASK
    torch.testing.assert_close(stats.logp_s, expected_s)
    torch.testing.assert_close(stats.logp_t, expected_t)
    torch.testing.assert_close(stats.r, expected_t - expected_s)


@pytest.mark.parametrize("arm", losses.ARMS)
def test_gradient_after_finalize_equals_autograd_on_the_reference_loss(arm):
    s64, t64, targets = _batch(2)
    s = s64.clone().requires_grad_()
    stats = losses.opsd_backward(s, t64, MASK, targets, arm, chunk_size=3)
    losses.finalize_grads([s], arm, stats.n_tokens, stats.sum_D)

    ref = s64.clone().requires_grad_()
    loss, D = reference(ref, t64, MASK, arm)
    loss.backward()
    torch.testing.assert_close(s.grad, ref.grad, atol=1e-7, rtol=1e-5)
    sum_D2 = float((D.detach() ** 2).sum())
    assert losses.loss_value(arm, stats.n_tokens, stats.sum_D, sum_D2) == pytest.approx(float(loss.detach()),
                                                                                         rel=1e-6)
    assert bool((s.grad[~MASK] == 0).all())  # masked positions get no gradient


@pytest.mark.parametrize("arm,tau", [("van", None), ("sq", None), ("sq", 2.0)])
def test_micro_batching_is_exact_with_deferred_normalization(arm, tau):
    """Logits from shared weights W: three micro-batches (each padded to its own length) accumulate exactly the
    full batch's gradient, and both equal float64 autograd on the whole step's loss (capped sq too: C is the whole
    step's sum of c)."""
    g = torch.Generator().manual_seed(3)
    n_seq, n_pos, hidden = 5, 6, 4
    feats = torch.randn(n_seq, n_pos, hidden, generator=g, dtype=torch.float64)
    t64 = 2 * torch.randn(n_seq, n_pos, V, generator=g, dtype=torch.float64)
    targets = torch.randint(0, V, (n_seq, n_pos), generator=g)
    lengths = [6, 2, 5, 1, 3]
    mask = torch.arange(n_pos)[None] < torch.tensor(lengths)[:, None]
    W0 = torch.randn(hidden, V, generator=g, dtype=torch.float64)

    def accumulate(groups):
        W = W0.clone().requires_grad_()
        N, C = 0, 0.0
        for idx in groups:
            n = max(lengths[i] for i in idx)
            st = losses.opsd_backward(feats[idx, :n] @ W, t64[idx, :n], mask[idx, :n], targets[idx, :n], arm,
                                      chunk_size=2, tau=tau)
            N, C = N + st.n_tokens, C + st.sum_c
        losses.finalize_grads([W], arm, N, C)
        return W.grad

    whole = accumulate([[0, 1, 2, 3, 4]])
    split = accumulate([[0, 3], [1, 4], [2]])
    torch.testing.assert_close(split, whole)

    W = W0.clone().requires_grad_()
    loss, D = reference(feats @ W, t64, mask, arm, tau)
    loss.backward()
    torch.testing.assert_close(split, W.grad, atol=1e-7, rtol=1e-5)
    if tau is not None:  # the cap binds on some tokens and not on others
        assert 0 < int((D[mask] > tau).sum()) < int(mask.sum())


def test_tau_none_is_the_uncapped_sq_arm_bit_for_bit():
    s64, t64, targets = _batch(8)
    grads, stats = [], []
    for kwargs in ({}, {"tau": None}):
        s = s64.float().requires_grad_()
        stats.append(losses.opsd_backward(s, t64.float(), MASK, targets, "sq", chunk_size=3, **kwargs))
        grads.append(s.grad)
    assert torch.equal(grads[0], grads[1]) and torch.equal(stats[0].D, stats[1].D)
    assert stats[1].sum_c == stats[1].sum_D and stats[1].sum_cD == float((stats[1].D * stats[1].D).sum())
    s = stats[1]
    assert losses.loss_value("sq", s.n_tokens, s.sum_D, s.sum_cD) == losses.loss_value("sq", s.n_tokens, s.sum_D,
                                                                                         s.sum_cD, s.sum_c)
    van = losses.opsd_backward(s64.float().requires_grad_(), t64.float(), MASK, targets, "van")
    assert (van.sum_c, van.sum_cD) == (float(van.n_tokens), van.sum_D)


@pytest.mark.parametrize("chunk_size", [1, 3, 64])
def test_capped_gradient_matches_float64_autograd_on_sum_cD_over_sum_c(chunk_size):
    s64, t64, targets = _batch(9)
    D = reference(s64, t64, MASK, "sq")[1][MASK]
    tau = float(D.median())  # about half of the valid tokens are capped
    s = s64.clone().requires_grad_()
    stats = losses.opsd_backward(s, t64, MASK, targets, "sq", chunk_size=chunk_size, tau=tau)
    losses.finalize_grads([s], "sq", stats.n_tokens, stats.sum_c)
    ref = s64.clone().requires_grad_()
    loss, D_full = reference(ref, t64, MASK, "sq", tau)
    loss.backward()
    torch.testing.assert_close(s.grad, ref.grad, atol=1e-7, rtol=1e-5)
    c = D_full.detach().clamp(max=tau) * MASK
    assert stats.sum_c == pytest.approx(float(c.sum()), rel=1e-6)
    assert stats.sum_cD == pytest.approx(float((c * D_full.detach()).sum()), rel=1e-6)
    assert losses.loss_value("sq", stats.n_tokens, stats.sum_D, stats.sum_cD, stats.sum_c) == pytest.approx(
        float(loss.detach()), rel=1e-6)
    assert bool((s.grad[~MASK] == 0).all())
    uncapped = s64.clone().requires_grad_()
    losses.opsd_backward(uncapped, t64, MASK, targets, "sq", chunk_size=chunk_size)
    losses.finalize_grads([uncapped], "sq", stats.n_tokens, stats.sum_D)
    assert not torch.allclose(uncapped.grad, s.grad)  # the cap changes the gradient


def test_a_cap_above_every_D_is_exactly_uncapped():
    s64, t64, targets = _batch(10)
    D = reference(s64, t64, MASK, "sq")[1]
    runs = []
    for tau in (None, float(D.max()) + 1.0):
        s = s64.float().requires_grad_()
        st = losses.opsd_backward(s, t64.float(), MASK, targets, "sq", chunk_size=4, tau=tau)
        losses.finalize_grads([s], "sq", st.n_tokens, st.sum_c)
        runs.append((s.grad, st))
    (g0, st0), (g1, st1) = runs
    assert torch.equal(g0, g1) and (st0.sum_c, st0.sum_cD) == (st1.sum_c, st1.sum_cD)


def test_capped_weight_stats_and_loss_on_a_hand_example():
    D, tau = [0.1, 0.5, 2.0, 3.0], 1.0
    stats = losses.sq_weight_stats(D, tau)  # c = [0.1, 0.5, 1, 1], mean 0.65; w = c / 0.65
    assert stats["sq_w_mean"] == pytest.approx(1.0) and stats["sq_w_max"] == pytest.approx(1 / 0.65)
    assert stats["sq_eff_token_frac"] == pytest.approx(2.6**2 / (4 * 2.26))  # (sum c)^2 / (n sum c^2)
    assert stats["sq_capped_frac"] == 0.5  # 2.0 and 3.0 are above tau
    uncapped = losses.sq_weight_stats(D)  # w = D / mean D, as before the cap
    assert uncapped["sq_w_max"] == pytest.approx(3.0 / 1.4) and uncapped["sq_capped_frac"] is None
    assert losses.sq_weight_stats(D, 10.0)["sq_w_max"] == uncapped["sq_w_max"]  # nothing capped
    assert losses.sq_weight_stats(D, 10.0)["sq_capped_frac"] == 0.0
    # loss = sum c D / sum c = (0.01 + 0.25 + 2 + 3) / 2.6
    assert losses.loss_value("sq", 4, 5.6, 5.26, 2.6) == pytest.approx(5.26 / 2.6)
    assert losses.loss_value("sq", 4, 5.6, 0.0, 0.0) != losses.loss_value("sq", 4, 5.6, 0.0, 0.0)  # nan


def test_the_cap_must_be_positive_finite_and_sq_only():
    s64, t64, targets = _batch(11)
    for arm, tau, match in [("van", 1.4, "sq arm only"), ("sq", 0.0, "> 0"), ("sq", -1.0, "> 0"),
                            ("sq", float("inf"), "> 0"), ("sq", float("nan"), "> 0"), ("sq", True, "> 0"),
                            ("sq", "1.4", "> 0")]:
        with pytest.raises(ValueError, match=match):
            losses.opsd_backward(s64.clone().requires_grad_(), t64, MASK, targets, arm, tau=tau)


def test_sq_is_van_with_normalized_D_weights():
    """sq's gradient = sum_t w_t (p_S - p_T) / N with w = D / mean(D), and the weights average to 1."""
    s64, t64, targets = _batch(4)
    sq = s64.clone().requires_grad_()
    stats = losses.opsd_backward(sq, t64, MASK, targets, "sq", chunk_size=4)
    losses.finalize_grads([sq], "sq", stats.n_tokens, stats.sum_D)
    D = stats.D.double()
    w = D / (D.sum() / stats.n_tokens)
    expected = w[..., None] * (s64.softmax(-1) - t64.softmax(-1)) * MASK[..., None] / stats.n_tokens
    torch.testing.assert_close(sq.grad, expected, atol=1e-7, rtol=1e-5)

    weights = losses.sq_weight_stats(D[MASK].numpy())
    assert weights["sq_w_mean"] == pytest.approx(1.0)
    assert weights["sq_w_max"] == pytest.approx(float(w[MASK].max()))
    assert 0 < weights["sq_eff_token_frac"] < 1
    assert losses.sq_weight_stats([0.3, 0.3, 0.3])["sq_eff_token_frac"] == pytest.approx(1.0)
    assert losses.sq_weight_stats([1.0, 0.0, 0.0, 0.0])["sq_eff_token_frac"] == pytest.approx(0.25)
    assert losses.sq_weight_stats([])["sq_w_max"] is None


def test_non_finite_logits_at_masked_positions_do_not_leak():
    s64, t64, targets = _batch(5)
    s64[~MASK] = float("nan")
    t64[~MASK] = float("inf")
    for arm in losses.ARMS:
        s = s64.float().requires_grad_()
        stats = losses.opsd_backward(s, t64.float(), MASK, targets, arm)
        assert bool(torch.isfinite(s.grad).all()) and bool((s.grad[~MASK] == 0).all())
        assert bool(torch.isfinite(stats.D).all()) and math.isfinite(stats.sum_cD)


def test_bf16_logits_get_a_bf16_gradient_from_fp32_math():
    s64, t64, targets = _batch(6)
    s = s64.bfloat16().requires_grad_()
    stats = losses.opsd_backward(s, t64.bfloat16(), MASK, targets, "sq", chunk_size=2)
    assert s.grad.dtype == torch.bfloat16 and stats.D.dtype == torch.float32
    _, D_ref = reference(s64.bfloat16().double(), t64.bfloat16().double(), MASK, "sq")
    torch.testing.assert_close(stats.D.double(), D_ref, atol=1e-5, rtol=1e-5)  # fp32 math on the bf16 values


def test_input_checks():
    s64, t64, targets = _batch(7)
    with pytest.raises(ValueError, match="arm"):
        losses.opsd_backward(s64.clone().requires_grad_(), t64, MASK, targets, "jsd")
    with pytest.raises(ValueError, match="require grad"):
        losses.opsd_backward(s64, t64, MASK, targets, "van")
    with pytest.raises(ValueError, match="shapes"):
        losses.opsd_backward(s64.clone().requires_grad_(), t64[:, :3], MASK, targets, "van")
    p = torch.zeros(2, requires_grad=True)
    p.grad = torch.ones(2)
    with pytest.raises(ValueError, match="normalize"):
        losses.finalize_grads([p], "van", 0, 1.0)
    with pytest.raises(ValueError, match="normalize"):
        losses.finalize_grads([p], "sq", 5, 0.0)
    assert losses.finalize_grads([p], "van", 4, 0.0) == 4.0 and p.grad.tolist() == [0.25, 0.25]
    assert losses.loss_value("sq", 3, 2.0, 1.0) == 0.5 and losses.loss_value("van", 4, 2.0, 9.9) == 0.5
