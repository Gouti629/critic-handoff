from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from critic_handoff import scoring  # noqa: E402

PROMPTS = [[5, 6, 7], [8, 9, 10, 11, 12, 13], [14, 15]]
COMPLETIONS = [[20, 21, 22, 23], [24], [25, 26, 27, 28, 29, 30]]


def test_build_batch_layout():
    b = scoring.build_batch([[1, 2], [3]], [[7], [8, 9, 10]], pad_token_id=0)
    assert (b["P"], b["T"]) == (2, 3)
    assert b["input_ids"].tolist() == [[1, 2, 7, 0, 0], [0, 3, 8, 9, 10]]
    assert b["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [0, 1, 1, 1, 1]]
    assert b["completion_mask"].tolist() == [[True, False, False], [True, True, True]]


def test_padding_invariance(tiny_qwen3):
    """(a) batched logits equal single-sequence logits."""
    with torch.no_grad():
        batched, mask = scoring.completion_logits(tiny_qwen3, PROMPTS, COMPLETIONS)
        assert batched.shape == (3, 6, 101)
        for i, (p, c) in enumerate(zip(PROMPTS, COMPLETIONS)):
            single, single_mask = scoring.completion_logits(tiny_qwen3, [p], [c])
            assert single.shape == (1, len(c), 101) and bool(single_mask.all())
            assert int(mask[i].sum()) == len(c)
            torch.testing.assert_close(batched[i, : len(c)], single[0], atol=1e-5, rtol=1e-4)


def test_logits_to_keep_and_full_slice_agree(tiny_qwen3, monkeypatch):
    with torch.no_grad():
        fast, _ = scoring.completion_logits(tiny_qwen3, PROMPTS, COMPLETIONS)
        monkeypatch.setattr(scoring, "_supports_logits_to_keep", lambda model: False)
        slow, _ = scoring.completion_logits(tiny_qwen3, PROMPTS, COMPLETIONS)
    torch.testing.assert_close(fast, slow, atol=1e-6, rtol=1e-5)


def _greedy(model, prompt, steps):
    ids, out = list(prompt), []
    with torch.no_grad():
        for _ in range(steps):
            nxt = int(model(torch.tensor([ids])).logits[0, -1].argmax())
            out.append(nxt)
            ids.append(nxt)
    return out


def test_row_t_predicts_completion_token_t(tiny_qwen3):
    """(b) with greedy completions, the argmax of row t is exactly completion token t (also under padding)."""
    prompts = [[3, 4, 5, 6, 7, 8, 9], [10, 11]]
    completions = [_greedy(tiny_qwen3, p, n) for p, n in zip(prompts, (5, 9))]
    with torch.no_grad():
        logits, mask = scoring.completion_logits(tiny_qwen3, prompts, completions)
    for i, c in enumerate(completions):
        assert logits[i, : len(c)].argmax(-1).tolist() == c


def test_kl_zero_for_identical_and_positive_for_different_prompts(tiny_qwen3):
    """(c) D = 0 when teacher == student; D > 0 on every real token when the teacher prompt differs."""
    with torch.no_grad():
        s_logits, mask = scoring.completion_logits(tiny_qwen3, PROMPTS, COMPLETIONS)
        targets = scoring.completion_targets(COMPLETIONS)
        D, r = scoring.per_token_fkl(s_logits, s_logits.clone(), mask, targets)
        assert torch.equal(D, torch.zeros_like(D)) and torch.equal(r, torch.zeros_like(r))

        teacher_prompts = [[40, 41, 42, 43] + p for p in PROMPTS]  # e.g. a reference solution added
        t_logits, _ = scoring.completion_logits(tiny_qwen3, teacher_prompts, COMPLETIONS)
        D, r = scoring.per_token_fkl(s_logits, t_logits, mask, targets, chunk_size=2)
    assert bool((D[mask] > 0).all())
    assert bool((D[~mask] == 0).all()) and bool((r[~mask] == 0).all())


def test_r_is_the_sampled_token_log_ratio_and_chunking_is_exact():
    torch.manual_seed(1)
    s, t = torch.randn(2, 5, 11), torch.randn(2, 5, 11)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    targets = torch.randint(0, 11, (2, 5))
    D1, r1 = scoring.per_token_fkl(s, t, mask, targets, chunk_size=1)
    D2, r2 = scoring.per_token_fkl(s.bfloat16(), t.bfloat16(), mask, targets, chunk_size=64)
    log_s, log_t = s.log_softmax(-1), t.log_softmax(-1)
    expected_D = (log_t.exp() * (log_t - log_s)).sum(-1) * mask
    expected_r = (log_t.gather(-1, targets[..., None]) - log_s.gather(-1, targets[..., None])).squeeze(-1) * mask
    torch.testing.assert_close(D1, expected_D)
    torch.testing.assert_close(r1, expected_r)
    assert D2.dtype == torch.float32  # bf16 inputs, fp32 math
    torch.testing.assert_close(D2, expected_D, atol=0.05, rtol=0.05)
    assert scoring.per_token_fkl(s, t, mask)[1] is None


def test_forward_kl_gradient_is_p_student_minus_p_teacher():
    """(d) d/dz_S sum_t D_t = p_S - p_T on real tokens, 0 on padding."""
    torch.manual_seed(2)
    s = torch.randn(2, 4, 13, dtype=torch.float64, requires_grad=True)
    t = torch.randn(2, 4, 13, dtype=torch.float64)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    D, _ = scoring.per_token_fkl(s, t, mask, chunk_size=3)
    D.sum().backward()
    expected = (s.detach().float().softmax(-1) - t.float().softmax(-1)) * mask[..., None]
    torch.testing.assert_close(s.grad.float(), expected, atol=1e-6, rtol=1e-5)


class PieceTokenizer:
    """Token id -> text piece; id 0 is a special token."""

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.pieces[i] for i in ids if not (skip_special_tokens and i == 0))


def _brute_force_mask(ids, tok, marker="\\boxed"):
    text = tok.decode(ids, skip_special_tokens=True)
    start = text.rfind(marker)
    if start < 0:
        return [False] * len(ids)
    lengths = [len(tok.decode(ids[: t + 1], skip_special_tokens=True)) for t in range(len(ids))]
    first = next(t for t, n in enumerate(lengths) if n > start)
    return [t >= first for t in range(len(ids))]


def test_answer_token_mask_matches_cumulative_decode_lengths():
    tok = PieceTokenizer(["<eos>", "So", " \\boxed{1}", " is", " wrong", ";", " answer", " $\\", "boxed", "{",
                          "4", "2", "}$", ".", " ok"])
    cases = [
        [1, 6, 7, 8, 9, 10, 11, 12, 13, 0],  # marker split across tokens " $\\" + "boxed"
        [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 0],  # two boxes: only the final one counts
        [1, 3, 4, 13, 14, 0],  # no box at all
        [7, 8, 9, 10, 12],  # box in the first token
    ]
    for ids in cases:
        assert scoring.answer_token_mask(ids, tok) == _brute_force_mask(ids, tok)
    assert scoring.answer_token_mask(cases[0], tok)[:3] == [False, False, True]
    assert scoring.answer_token_mask([], tok) == []
