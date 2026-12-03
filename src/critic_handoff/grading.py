"""Binary correctness: the last ``\\boxed{}`` of a completion against the example's answer.

``grade`` wraps eval-anything's ``math_verify`` scorer (HuggingFace math-verify, no last-number fallback).
configs/evals.yaml selects the same scorer for the MATH-500 and GSM8K evals, so rewards, filtering and evals
all share one grader. Examples store clean answers, so no ``delimiter`` is passed here.

Truncation rule (README, "Decisions"): grading looks only at the text. A completion cut off at max_new_tokens
that had already boxed the right answer scores 1, here and in eval-anything alike, because eval-anything
cannot apply a truncation penalty. Truncation is tracked instead: every stage logs the truncation rate and
the share of samples that were truncated but still scored 1.

eval-anything disables math-verify's own timeouts (they break off the main thread). A pathological answer
could then hang sympy, so ``grade`` can apply its own SIGALRM limit when it runs on a POSIX main thread.
That covers in-process grading and ``grade_many``'s worker processes.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import re
import signal
import threading
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from importlib import metadata

logger = logging.getLogger(__name__)

GRADER_NAME = "eval_anything.rewards.scorers.math_verify"
MIN_EVAL_ANYTHING = (0, 2, 0)

_scorer_fn = None


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", text)[:3])


def _get_scorer():
    global _scorer_fn
    if _scorer_fn is None:
        import eval_anything
        from eval_anything.rewards.scorers import math_verify

        found = getattr(eval_anything, "__version__", "0.1.0")
        if _version_tuple(found) < MIN_EVAL_ANYTHING:
            raise ImportError(
                f"eval-anything >= {'.'.join(map(str, MIN_EVAL_ANYTHING))} is required (found {found}); "
                "reinstall with `pip install -e .`"
            )
        _scorer_fn = math_verify
    return _scorer_fn


class _GradeTimeout(BaseException):
    """Raised from SIGALRM. A BaseException, so math-verify's ``except Exception`` blocks cannot swallow it."""


@contextmanager
def _time_limit(seconds: float | None) -> Iterator[None]:
    usable = (
        seconds is not None
        and seconds > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    if not usable:
        yield
        return

    def _on_alarm(signum, frame):
        raise _GradeTimeout()

    previous = signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def grade(completion: str, example: Mapping, timeout_s: float | None = None) -> int:
    """1 if the last ``\\boxed{...}`` in ``completion`` is equivalent to ``example["answer"]``, else 0.

    No ``\\boxed`` -> 0. ``timeout_s`` caps a single check (POSIX main thread only); a timeout scores 0.
    """
    if "\\boxed" not in completion:
        return 0
    scorer = _get_scorer()
    try:
        with _time_limit(timeout_s):
            score, _info = scorer(completion, str(example["answer"]))
    except _GradeTimeout:
        logger.warning("math-verify timed out after %ss; scoring 0 (answer %r)", timeout_s, example["answer"])
        return 0
    return 1 if score >= 1.0 else 0


def _grade_job(job: tuple[str, str, float | None]) -> int:
    completion, answer, timeout_s = job
    return grade(completion, {"answer": answer}, timeout_s)


def grade_many(
    completions: Sequence[str],
    answers: Sequence[str],
    num_workers: int = 0,
    timeout_s: float | None = None,
    chunksize: int = 64,
) -> list[int]:
    """Grade completion i against answers[i]. Uses a spawn process pool when ``num_workers > 1``."""
    if len(completions) != len(answers):
        raise ValueError(f"{len(completions)} completions but {len(answers)} answers")
    jobs = [(c, str(a), timeout_s) for c, a in zip(completions, answers)]
    workers = min(num_workers, os.cpu_count() or 1)
    if workers <= 1 or len(jobs) <= chunksize:
        return [_grade_job(job) for job in jobs]
    # spawn: the parent may hold a vLLM engine and CUDA state, which must not be forked.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        return list(pool.map(_grade_job, jobs, chunksize=chunksize))


def _dist_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def grader_info() -> dict:
    return {
        "name": GRADER_NAME,
        "eval_anything": _dist_version("eval-anything"),
        "math_verify": _dist_version("math-verify"),
    }


def grader_id(info: Mapping | None = None) -> str:
    """Identity string compared by promote_phase0.py: scorer plus the versions that define its behaviour."""
    info = info or grader_info()
    return f"{info['name']}|eval-anything=={info['eval_anything']}|math-verify=={info['math_verify']}"
