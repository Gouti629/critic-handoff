from __future__ import annotations

import sys
import time

import pytest

import grading_jobs
from conftest import needs_math_verify
from critic_handoff import grading
from critic_handoff.grading import GradingPool

# ------------------------------------------------------------------------- the real grader, in the pool


@pytest.fixture(scope="module")
def real_pool():
    """Real math-verify grading in killable workers, as the stages run it (needs math-verify)."""
    with GradingPool(num_workers=4, timeout_s=3) as pool:
        pool.grade_many(["\\boxed{1}"], ["1"])  # wait for a warm worker
        yield pool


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
def test_hand_checked_cases(real_pool, completion, answer, expected):
    assert real_pool.grade_many([completion], [answer]) == [expected]


@needs_math_verify
@pytest.mark.parametrize(
    "completion", ["\\boxed{9^{9^{9^{9}}}}", "\\boxed{10^{10^{10^{10}}}}", "\\boxed{(x+1)^{100000}}"]
)
def test_answers_that_hang_math_verify_score_zero(real_pool, completion):
    """math-verify never returns on these (sympy works on huge powers inside C); the pool kills the worker."""
    start = time.monotonic()
    assert real_pool.grade_many([completion], ["1"], detail=True) == [(0, "timeout")]
    assert time.monotonic() - start < real_pool.timeout_s + 5
    assert real_pool.grade_many(["\\boxed{2}"], ["2"]) == [1]  # the pool still grades


@needs_math_verify
def test_eval_scorer_in_the_pool(real_pool):
    """GradingPool.score is eval-anything's math_verify, with its kwargs and return shape, run in a worker."""
    score, info = real_pool.score("so \\boxed{1000}", "Natalia sold ... #### 1,000", delimiter="####")
    assert score == 1.0 and info["parsed"] == "1000" and info["failure_type"] == "correct"
    start = time.monotonic()
    assert real_pool.score("\\boxed{9^{9^{9^{9}}}}", "1") == (
        0.0, {"parsed": None, "status": "timeout", "failure_type": "timeout"})
    assert time.monotonic() - start < real_pool.timeout_s + 5


# ------------------------------------------------------------------------ pool mechanics (any Python)


def test_job_stuck_in_c_is_killed_and_the_pool_recovers():
    """A job spinning inside C (a huge integer power) cannot be stopped by SIGALRM; the worker is killed."""
    with GradingPool(num_workers=1, timeout_s=2, job=grading_jobs.scripted) as pool:
        assert pool.grade_many(["a"], ["a"]) == [1]  # worker up
        start = time.monotonic()
        assert pool.grade_many(["spin"], ["x"], detail=True) == [(0, "timeout")]
        assert time.monotonic() - start < pool.timeout_s + 3
        assert pool.grade_many(["a", "b", "c"], ["a", "x", "c"]) == [1, 0, 1]  # replacement worker grades
        assert pool.counts() == {"graded": 5, "timeouts": 1, "crashes": 0}


def test_crashes_score_zero_and_other_errors_propagate():
    with GradingPool(num_workers=2, timeout_s=10, job=grading_jobs.scripted) as pool:
        assert pool.grade_many(["crash", "a", "oom", "b"], ["x", "a", "x", "b"], detail=True) == [
            (0, "crash"), (1, "ok"), (0, "crash"), (1, "ok")]
        assert pool.counts()["crashes"] == 2
        with pytest.raises(ValueError, match="boom"):  # a bug, not a hard answer: never scored silently
            pool.grade_many(["boom"], ["x"])
        with pytest.raises(ValueError, match="answers"):
            pool.grade_many(["a", "b"], ["a"])


def test_pool_must_be_running_and_has_at_least_one_worker(cfg):
    cfg["grading"]["num_workers"] = 0
    pool = GradingPool(cfg, job=grading_jobs.scripted)
    assert pool.num_workers == 1 and pool.timeout_s == cfg["grading"]["timeout_s"]
    with pytest.raises(RuntimeError, match="not running"):
        pool.grade_many(["a"], ["a"])


def test_pool_refuses_to_start_without_math_verify(cfg, monkeypatch):
    monkeypatch.setattr(grading, "grader_info", lambda: {"name": "x", "eval_anything": "0.2.0", "math_verify": None})
    with pytest.raises(ImportError, match="math-verify"):
        GradingPool(cfg).start()


# ----------------------------------------------------------------- in-process grade() (workers run it)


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


def test_grade_in_process_with_a_fake_scorer(monkeypatch):
    def fake_scorer(output, ground_truth, **kwargs):
        from critic_handoff.data import last_boxed

        return (1.0 if last_boxed(output) == ground_truth else 0.0), {}

    monkeypatch.setattr(grading, "_scorer_fn", fake_scorer)
    assert [grading.grade(c, {"answer": a}) for c, a in [("\\boxed{1}", "1"), ("\\boxed{2}", "3"), ("x", 4)]] == [
        1, 0, 0]


@pytest.mark.skipif(sys.platform == "win32", reason="SIGALRM time limits are POSIX-only")
def test_soft_time_limit_stops_slow_python(monkeypatch):
    def slow(output, ground_truth, **kwargs):
        time.sleep(5)
        return 1.0, {}

    monkeypatch.setattr(grading, "_scorer_fn", slow)
    start = time.time()
    assert grading.grade("\\boxed{1}", {"answer": "1"}, timeout_s=0.2) == 0
    assert time.time() - start < 2


def test_workers_silence_math_verifys_timeout_warning(monkeypatch):
    """eval-anything disables math-verify's own timeout, which then warns on every call; the pool's kill is the
    real timeout, so workers raise the math_verify logger to ERROR."""
    import logging
    import signal

    logger = logging.getLogger("math_verify")
    previous = logger.level
    monkeypatch.setattr(signal, "signal", lambda *args: None)  # keep this process's SIGTERM handler
    try:
        logger.setLevel(logging.NOTSET)
        grading._init_worker(False)
        assert logger.level == logging.ERROR
        assert not logging.getLogger("math_verify.grader").isEnabledFor(logging.WARNING)
    finally:
        logger.setLevel(previous)


def test_grader_identity_includes_versions():
    info = grading.grader_info()
    assert info["name"] == grading.GRADER_NAME
    gid = grading.grader_id(info)
    assert gid.startswith(grading.GRADER_NAME + "|eval-anything==")
    assert "|math-verify==" in gid
