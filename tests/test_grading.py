from __future__ import annotations

import sys
import time

import pytest

from conftest import needs_math_verify
from critic_handoff import grading


@needs_math_verify
@pytest.mark.parametrize(
    "completion,answer,expected",
    [
        ("So $x = \\boxed{\\dfrac{1}{2}}$.", "0.5", 1),  # fraction vs decimal
        ("The total is \\boxed{0.5}.", "\\dfrac{1}{2}", 1),
        ("He has \\boxed{72.0} clips.", "72", 1),  # trailing zero decimal
        ("The answer is 72.", "72", 0),  # no box -> 0, no last-number fallback
        ("The answer is \\boxed{71}.", "72", 0),  # wrong
        ("We get $\\boxed{\\frac{\\sqrt{3}}{2}}$.", "\\frac{\\sqrt{3}}{2}", 1),  # nested braces
        ("We get $\\boxed{\\frac{\\sqrt{3}}{2}}$.", "\\frac{1}{2}", 0),
        ("\\boxed{5}, wait, actually \\boxed{6}", "6", 1),  # the last box counts
        ("\\boxed{5}, wait, actually \\boxed{6}", "5", 0),
        ("\\boxed{1000}", "1000", 1),
    ],
)
def test_hand_checked_cases(completion, answer, expected):
    assert grading.grade(completion, {"answer": answer}) == expected


def test_no_box_scores_zero_without_calling_the_scorer(monkeypatch):
    def boom():
        raise AssertionError("scorer must not be called without a \\boxed")

    monkeypatch.setattr(grading, "_get_scorer", boom)
    assert grading.grade("The answer is 72", {"answer": "72"}) == 0


def test_grade_wraps_the_eval_anything_scorer_used_by_evals():
    """Rewards, filtering and evals share one function: eval-anything's math_verify scorer."""
    pytest.importorskip("eval_anything")
    from eval_anything.rewards.scorers import SCORERS

    assert grading._get_scorer() is SCORERS["math_verify"]
    assert grading.GRADER_NAME == "eval_anything.rewards.scorers.math_verify"


def _fake_scorer(output, ground_truth, **kwargs):
    from critic_handoff.data import last_boxed

    return (1.0 if last_boxed(output) == ground_truth else 0.0), {}


def test_grade_many_in_process(monkeypatch):
    monkeypatch.setattr(grading, "_scorer_fn", _fake_scorer)
    completions = ["\\boxed{1}", "\\boxed{2}", "no box", "\\boxed{4}"]
    answers = ["1", "3", "3", 4]
    assert grading.grade_many(completions, answers) == [1, 0, 0, 1]
    with pytest.raises(ValueError):
        grading.grade_many(completions, answers[:2])


@needs_math_verify
def test_grade_many_process_pool_matches_in_process():
    completions = [f"so \\boxed{{{i % 7}}}" for i in range(300)]
    answers = [str(i % 5) for i in range(300)]
    expected = [grading.grade(c, {"answer": a}) for c, a in zip(completions, answers)]
    assert grading.grade_many(completions, answers, num_workers=2, chunksize=32) == expected


@pytest.mark.skipif(sys.platform == "win32", reason="SIGALRM time limits are POSIX-only")
def test_timeout_scores_zero(monkeypatch):
    def slow(output, ground_truth, **kwargs):
        time.sleep(5)
        return 1.0, {}

    monkeypatch.setattr(grading, "_scorer_fn", slow)
    start = time.time()
    assert grading.grade("\\boxed{1}", {"answer": "1"}, timeout_s=0.2) == 0
    assert time.time() - start < 2


def test_grader_identity_includes_versions():
    info = grading.grader_info()
    assert info["name"] == grading.GRADER_NAME
    gid = grading.grader_id(info)
    assert gid.startswith(grading.GRADER_NAME + "|eval-anything==")
    assert "|math-verify==" in gid
