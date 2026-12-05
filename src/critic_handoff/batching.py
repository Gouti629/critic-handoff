"""Token-budget batching, shared by Phase 0 (kl stage forward batches) and Phase A (training micro-batches)."""

from __future__ import annotations

from collections.abc import Sequence


def token_budget_batches(lengths: Sequence[tuple[int, int]], max_tokens: int, max_batch: int) -> list[list[int]]:
    """Group item indices, shortest first, so batch_size * (max prompt + max completion) <= max_tokens.

    ``lengths`` holds (prompt_len, completion_len) per item: a padded batch is (B, P + T) with P and T the batch
    maxima (scoring.build_batch). An item over ``max_tokens`` on its own gets a batch of its own. At most
    ``max_batch`` items per batch.
    """
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i][0] + lengths[i][1], i))
    batches: list[list[int]] = []
    current: list[int] = []
    cur_p = cur_c = 0
    for i in order:
        p, c = lengths[i]
        new_p, new_c = max(cur_p, p), max(cur_c, c)
        if current and ((len(current) + 1) * (new_p + new_c) > max_tokens or len(current) >= max_batch):
            batches.append(current)
            current, new_p, new_c = [], p, c
        current.append(i)
        cur_p, cur_c = new_p, new_c
    if current:
        batches.append(current)
    return batches
