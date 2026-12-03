"""Job functions for GradingPool tests.

A plain module, not a test file, so spawned grading workers can import it by name (spawned processes get the
parent's sys.path, which pytest gives the tests/ directory).
"""

from __future__ import annotations

import os
import time


def scripted(completion: str, answer: str, soft_timeout_s: float | None) -> tuple[int, str]:
    """Stands in for grading._grade_job; the completion text picks the behaviour."""
    if completion == "spin":  # a huge long-integer power runs inside C, where SIGALRM cannot interrupt it
        base = 9
        _ = base ** (base**base)
        return 1, "ok"
    if completion == "crash":  # the worker process dies, as with an OOM kill
        time.sleep(0.5)  # let the parent register the job as started first
        os._exit(3)
    if completion == "oom":
        raise MemoryError("simulated")
    if completion == "boom":
        raise ValueError("boom")
    return int(completion == answer), "ok"
