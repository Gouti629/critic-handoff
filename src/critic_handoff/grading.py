"""Binary correctness: the last ``\\boxed{}`` of a completion against the example's answer.

``grade`` wraps eval-anything's ``math_verify`` scorer (HuggingFace math-verify, no last-number fallback).
configs/evals.yaml selects the same scorer for the MATH-500 and GSM8K evals, so rewards, filtering and evals
all share one grader. Examples store clean answers, so no ``delimiter`` is passed here.

Truncation rule (README, "Decisions"): grading looks only at the text. A completion cut off at max_new_tokens
that had already boxed the right answer scores 1, here and in eval-anything alike, because eval-anything
cannot apply a truncation penalty. Truncation is tracked instead: every stage logs the truncation rate and
the share of samples that were truncated but still scored 1.

Grading runs only in killable worker processes (GradingPool). eval-anything runs math-verify with its own
timeouts disabled, and some answers never come back: \\boxed{9^{9^{9^{9}}}} or \\boxed{(x+1)^{100000}} make
sympy evaluate huge powers inside C code, where no Python-level limit (SIGALRM included) can interrupt it.
Each job therefore runs in a pebble worker that is killed and replaced once the job exceeds
grading.timeout_s; the job scores 0 and is counted as a timeout. Workers also keep a SIGALRM limit at 90% of
timeout_s, which stops slow pure-Python work without the cost of a restart. Stage code never runs
math-verify in the main process, which may hold the vLLM engine.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import re
import signal
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
from importlib import metadata
from typing import Any

logger = logging.getLogger(__name__)

GRADER_NAME = "eval_anything.rewards.scorers.math_verify"
MIN_EVAL_ANYTHING = (0, 2, 0)
SOFT_TIMEOUT_FRACTION = 0.9  # in-worker SIGALRM limit, as a fraction of grading.timeout_s
OK, TIMEOUT, CRASH = "ok", "timeout", "crash"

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
    """SIGALRM limit (POSIX main thread only). Interrupts Python bytecode, NOT code running inside C."""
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


# --------------------------------------------------------------------------------- worker-side functions


def _grade_job(completion: str, answer: str, soft_timeout_s: float | None) -> tuple[int, str]:
    """(0/1, "ok" | "timeout") for one completion; what GradingPool workers run."""
    if "\\boxed" not in completion:
        return 0, OK
    scorer = _get_scorer()
    try:
        with _time_limit(soft_timeout_s):
            score, _info = scorer(completion, answer)
    except _GradeTimeout:
        return 0, TIMEOUT
    return (1 if score >= 1.0 else 0), OK


def _eval_scorer_job(output: str, ground_truth: str, kwargs: dict, soft_timeout_s: float | None):
    """eval-anything's math_verify(output, ground_truth, **kwargs) in a worker: ((score, info) or None, status)."""
    scorer = _get_scorer()
    try:
        with _time_limit(soft_timeout_s):
            return scorer(output, ground_truth, **kwargs), OK
    except _GradeTimeout:
        return None, TIMEOUT


def _init_worker(warm: bool) -> None:
    """Worker start-up. Runs before the worker takes a task, so it never counts against a job's timeout."""
    # eval-anything calls math-verify with its timeout disabled, and math-verify warns about that on every
    # call. The pool's kill is the real timeout, so the warning is noise.
    logging.getLogger("math_verify").setLevel(logging.ERROR)
    if os.name != "nt":
        # pebble stops a timed-out worker with terminate() (SIGTERM). Its workers handle SIGTERM in Python, which
        # cannot run while sympy is stuck in C, so pebble would wait 3 s before SIGKILL. The default action kills
        # the process at once. (On Windows terminate() is TerminateProcess, already immediate.)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if warm:
        # Import eval-anything (torch) and math-verify and build the parser now, and refuse to start a worker whose
        # grader does not work: a failing initializer breaks the pool loudly instead of scoring everything 0.
        if _grade_job("\\boxed{\\frac{1}{2}}", "0.5", None) != (1, OK):
            raise RuntimeError("grader self-check failed: \\boxed{\\frac{1}{2}} vs 0.5 did not score 1")


# ------------------------------------------------------------------------------------- main-process API


def grade(completion: str, example: Mapping, timeout_s: float | None = None) -> int:
    """1 if the last ``\\boxed{...}`` in ``completion`` is equivalent to ``example["answer"]``, else 0.

    No ``\\boxed`` -> 0. Runs math-verify IN THE CALLING PROCESS, with only the SIGALRM ``timeout_s`` (which
    cannot stop sympy inside C code). Fine for tests and inside GradingPool workers; stage code must use
    GradingPool.
    """
    score, status = _grade_job(completion, str(example["answer"]), timeout_s)
    if status == TIMEOUT:
        logger.warning("math-verify hit the %ss time limit; scoring 0 (answer %r)", timeout_s, example["answer"])
    return score


def _require_grader() -> None:
    """Fail in the main process with a clear message if the grading stack is missing (nothing is graded here)."""
    info = grader_info()
    if info["math_verify"] is None:
        raise ImportError("math-verify is not installed (it needs Python >= 3.10); run `pip install -e .`")
    if info["eval_anything"] is None or _version_tuple(info["eval_anything"]) < MIN_EVAL_ANYTHING:
        raise ImportError(f"eval-anything >= 0.2.0 is required (found {info['eval_anything']})")


class GradingPool:
    """Killable worker processes that run math-verify. The only way stage code grades.

        with GradingPool(cfg) as pool:
            rewards = pool.grade_many(texts, answers)                # [0/1, ...]
            detailed = pool.grade_many(texts, answers, detail=True)  # [(0/1, "ok" | "timeout" | "crash"), ...]

    Use one pool per stage: workers import eval-anything (and so torch) when they start, which is slow. Each job
    gets ``grading.timeout_s`` from the moment a worker starts it (time spent queued does not count). Past that,
    pebble kills and replaces the worker and the job scores 0. A worker that dies, or a job that raises
    MemoryError, also scores 0. Both are logged with the answer and the first 200 characters of the completion
    and counted in ``counts()``. Any other error propagates.

    ``job`` swaps the grading function (for tests): a module-level callable
    ``(completion, answer, soft_timeout_s) -> (score, status)``; workers then skip the math-verify warm-up.
    """

    def __init__(
        self,
        cfg: Mapping | None = None,
        *,
        num_workers: int | None = None,
        timeout_s: float | None = None,
        job: Callable[[str, str, float | None], tuple[int, str]] | None = None,
    ):
        grading_cfg = (cfg or {}).get("grading") or {}
        if timeout_s is None and "timeout_s" not in grading_cfg:
            raise ValueError("GradingPool needs cfg['grading']['timeout_s'] or timeout_s=")
        self.num_workers = max(1, int(grading_cfg.get("num_workers", 1) if num_workers is None else num_workers))
        self.timeout_s = float(grading_cfg["timeout_s"] if timeout_s is None else timeout_s)
        self.soft_timeout_s = SOFT_TIMEOUT_FRACTION * self.timeout_s
        self._job = job or _grade_job
        self._warm = job is None
        self._pool = None
        self._counts: Counter = Counter()

    def __enter__(self) -> GradingPool:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(force=exc_type is not None)

    def start(self) -> None:
        if self._pool is not None:
            return
        if self._warm:
            _require_grader()
        from pebble import ProcessPool

        # spawn: the parent may hold a vLLM engine and CUDA state, which must not be forked.
        self._pool = ProcessPool(
            max_workers=self.num_workers,
            initializer=_init_worker,
            initargs=(self._warm,),
            context=multiprocessing.get_context("spawn"),
        )
        logger.info("grading pool: %d worker processes, %gs timeout per job", self.num_workers, self.timeout_s)

    def close(self, force: bool = False) -> None:
        pool, self._pool = self._pool, None
        if pool is None:
            return
        if force:
            pool.stop()  # do not wait for queued jobs: an error is already propagating
        else:
            pool.close()
        pool.join()

    def counts(self) -> dict[str, int]:
        """{"graded", "timeouts", "crashes"} since the pool was created."""
        return {key: int(self._counts[key]) for key in ("graded", "timeouts", "crashes")}

    def _schedule(self, function: Callable, args: tuple):
        if self._pool is None:
            raise RuntimeError("GradingPool is not running; use `with GradingPool(cfg) as pool:`")
        return self._pool.schedule(function, args=args, timeout=self.timeout_s)

    def _resolve(self, future, completion: str, answer: str) -> tuple[Any, str]:
        """(value, status) of one job; timeouts and crashes become (None, status), are logged and counted."""
        from pebble import ProcessExpired

        try:
            value, status = future.result()
            how = f"exceeded the {self.soft_timeout_s:g}s in-worker limit"
        except FuturesTimeoutError:
            value, status, how = None, TIMEOUT, f"exceeded {self.timeout_s:g}s; worker killed"
        except (ProcessExpired, MemoryError) as exc:
            value, status, how = None, CRASH, f"worker failed: {type(exc).__name__}: {exc}"
        self._counts["graded"] += 1
        if status != OK:
            self._counts["timeouts" if status == TIMEOUT else "crashes"] += 1
            logger.warning("grading %s (%s); scoring 0. answer=%r completion[:200]=%r",
                           status, how, answer, completion[:200])
        return value, status

    def grade_many(
        self, completions: Sequence[str], answers: Sequence[object], detail: bool = False
    ) -> list[int] | list[tuple[int, str]]:
        """Grade completion i against answers[i]; with ``detail``, return (score, status) pairs."""
        if len(completions) != len(answers):
            raise ValueError(f"{len(completions)} completions but {len(answers)} answers")
        answers = [str(a) for a in answers]
        futures = [self._schedule(self._job, (c, a, self.soft_timeout_s)) for c, a in zip(completions, answers)]
        results = []
        for future, completion, answer in zip(futures, completions, answers):
            value, status = self._resolve(future, completion, answer)
            results.append((int(value) if status == OK else 0, status))
        return results if detail else [score for score, _ in results]

    def score(self, output: str, ground_truth: object, **kwargs) -> tuple[float, dict]:
        """eval-anything's math_verify(output, ground_truth, **kwargs), run in a worker.

        Same return shape as the scorer; a timeout or crash returns (0.0, {"parsed": None, "status": <status>,
        "failure_type": <status>}). evaluation.pooled_math_verify installs this in place of the in-process scorer.
        """
        future = self._schedule(_eval_scorer_job, (output, str(ground_truth), dict(kwargs), self.soft_timeout_s))
        value, status = self._resolve(future, output, str(ground_truth))
        if status == OK:
            return value
        return 0.0, {"parsed": None, "status": status, "failure_type": status}


# ------------------------------------------------------------------------------------------- identity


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
