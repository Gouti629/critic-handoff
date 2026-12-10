"""Datasets with stable IDs, the train pool and its contamination check, and the filtered-pool rules.

Every example is a dict ``{id, source, level, question, solution, answer}``:

``gsm8k-train-<i>`` / ``gsm8k-test-<i>``
    openai/gsm8k (main). answer = text after "####" with commas removed. solution = the reasoning with
    calculator annotations ``<<...>>`` stripped, plus ``"\\nThe final answer is \\boxed{ANSWER}."``.
``math-train-<subject>-<i>``
    EleutherAI/hendrycks_math train, levels 3-5 of all seven subjects. answer = the last ``\\boxed{...}`` of
    the solution (brace-matched). Rows without one (or with an empty one), or with an unparsable level
    ("Level ?"), are skipped and counted by reason.
``math500-<i>``
    HuggingFaceH4/MATH-500 test. answer = its ``answer`` field.

``<i>`` is the row index within the source split (and subject), so an ID names the same question only at a
fixed dataset revision. configs/base.yaml pins every dataset to a Hub commit and config loading rejects
anything else, so the loaders always read the pinned commit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

_GSM8K_CALC_RE = re.compile(r"<<.*?>>")
_LEVEL_RE = re.compile(r"^\s*Level\s+(\d+)\s*$")
_BOXED = "\\boxed{"
_EPS = 1e-9


class ContaminationError(RuntimeError):
    """Train-pool questions also appear in an eval set."""


# ---------------------------------------------------------------------------------------------- parsing


def last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` in ``text``, brace-matched; None if there is none or it is unclosed."""
    start = text.rfind(_BOXED)
    if start < 0:
        return None
    begin = start + len(_BOXED)
    depth = 1
    for i in range(begin, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[begin:i]
    return None


def parse_level(value: object) -> int | None:
    """'Level 3' -> 3 and 3 -> 3; anything else ('Level ?') -> None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    match = _LEVEL_RE.match(str(value))
    return int(match.group(1)) if match else None


def split_gsm8k_answer(raw: str) -> tuple[str, str]:
    """(reasoning without <<calc>> annotations, final answer without commas) from a GSM8K answer field."""
    if "####" not in raw:
        raise ValueError(f"GSM8K answer has no '####': {raw[:80]!r}")
    reasoning, _, final = raw.rpartition("####")
    return _GSM8K_CALC_RE.sub("", reasoning).strip(), final.strip().replace(",", "")


def gsm8k_solution(reasoning: str, answer: str) -> str:
    return f"{reasoning}\nThe final answer is \\boxed{{{answer}}}."


def gsm8k_example(row: Mapping, idx: int, split: str) -> dict:
    reasoning, answer = split_gsm8k_answer(row["answer"])
    return {
        "id": f"gsm8k-{split}-{idx}",
        "source": "gsm8k",
        "level": None,
        "question": row["question"],
        "solution": gsm8k_solution(reasoning, answer),
        "answer": answer,
    }


def math_train_example(
    row: Mapping, idx: int, subject: str, levels: Iterable[int]
) -> tuple[dict | None, str | None]:
    """(example, None), or (None, skip_reason) for rows that do not belong in the pool."""
    level = parse_level(row["level"])
    if level is None:
        return None, "unparsable_level"
    if level not in set(levels):
        return None, "level_out_of_range"
    answer = last_boxed(row["solution"])
    if answer is None:
        return None, "no_boxed_answer"
    if not answer.strip():  # e.g. math-train-number_theory-661: the source solution has an empty \boxed{}
        return None, "empty_boxed_answer"
    return {
        "id": f"math-train-{subject}-{idx}",
        "source": "math",
        "level": level,
        "question": row["problem"],
        "solution": row["solution"],
        "answer": answer.strip(),
    }, None


def math500_example(row: Mapping, idx: int) -> dict:
    return {
        "id": f"math500-{idx}",
        "source": "math500",
        "level": parse_level(row["level"]),
        "question": row["problem"],
        "solution": row["solution"],
        "answer": str(row["answer"]).strip(),
    }


# ---------------------------------------------------------------------------------------------- loading


def _load_rows(path: str, name: str | None, split: str, revision: str) -> list[dict]:
    from datasets import load_dataset

    return load_dataset(path, name, split=split, revision=revision).to_list()


def load_gsm8k(cfg: Mapping, split: str) -> list[dict]:
    d = cfg["data"]["gsm8k"]
    rows = _load_rows(d["path"], d.get("name"), split, d["revision"])
    return [gsm8k_example(row, i, split) for i, row in enumerate(rows)]


def load_math_train(cfg: Mapping) -> tuple[list[dict], dict[str, int]]:
    d = cfg["data"]["math_train"]
    levels = set(d["levels"])
    examples: list[dict] = []
    skipped: Counter = Counter()
    for subject in d["subjects"]:
        rows = _load_rows(d["path"], subject, d["split"], d["revision"])
        for i, row in enumerate(rows):
            example, reason = math_train_example(row, i, subject, levels)
            if example is None:
                skipped[reason] += 1
            else:
                examples.append(example)
    return examples, dict(skipped)


def load_math500(cfg: Mapping) -> list[dict]:
    d = cfg["data"]["math500"]
    rows = _load_rows(d["path"], None, d["split"], d["revision"])
    return [math500_example(row, i) for i, row in enumerate(rows)]


def load_eval_sets(cfg: Mapping) -> dict[str, list[dict]]:
    return {"math500": load_math500(cfg), "gsm8k_test": load_gsm8k(cfg, "test")}


# --------------------------------------------------------------------------- pool hygiene and identity


def normalize_question(question: str) -> str:
    return " ".join(question.lower().split())


def find_overlaps(train: Sequence[Mapping], eval_sets: Mapping[str, Sequence[Mapping]]) -> list[tuple[str, str]]:
    """(train_id, eval_id) pairs whose normalized question text is identical."""
    index: dict[str, list[str]] = {}
    for examples in eval_sets.values():
        for ex in examples:
            index.setdefault(normalize_question(ex["question"]), []).append(ex["id"])
    return [(ex["id"], eid) for ex in train for eid in index.get(normalize_question(ex["question"]), [])]


def check_contamination(train: Sequence[Mapping], eval_sets: Mapping[str, Sequence[Mapping]]) -> int:
    """Log the number of train questions found in the eval sets; raise ContaminationError if any."""
    overlaps = find_overlaps(train, eval_sets)
    n_train = len({train_id for train_id, _ in overlaps})
    sizes = ", ".join(f"{name} ({len(v)})" for name, v in eval_sets.items())
    logger.info("contamination check: %d of %d train-pool questions appear in %s", n_train, len(train), sizes)
    if overlaps:
        raise ContaminationError(f"{n_train} train-pool questions appear in eval sets, e.g. {overlaps[:5]}")
    return n_train


def drop_duplicate_questions(examples: Sequence[dict]) -> tuple[list[dict], list[str]]:
    """Keep the first example of each normalized question; return (kept, dropped ids)."""
    seen: set[str] = set()
    kept, dropped = [], []
    for ex in examples:
        key = normalize_question(ex["question"])
        if key in seen:
            dropped.append(ex["id"])
        else:
            seen.add(key)
            kept.append(ex)
    return kept, dropped


def pool_fingerprint(examples: Iterable[Mapping]) -> str:
    """id, answer and question of every example, in order. Unchanged since Phase 0: recorded runs, resume states and
    tests/test_config_pins.py depend on it. pool_fingerprint_v2 covers the reference solutions too."""
    h = hashlib.sha256()
    for ex in examples:
        h.update(f"{ex['id']}\t{ex['answer']}\t{ex['question']}\n".encode())
    return h.hexdigest()[:16]


POOL_FINGERPRINTS = "data/pool_fingerprint_v2.json"  # scripts/pool_fingerprint.py writes it; runs check against it


def pool_fingerprint_v2(examples: Iterable[Mapping]) -> str:
    """id, answer, question AND solution of every example, in order: the solution is the teacher's input (Phase A,
    and B1 plus the ramp in Phase B), so a loader or library change that alters it shows up here. Each field is
    JSON-encoded, so a tab or newline inside a text cannot shift one field into the next."""
    h = hashlib.sha256()
    for ex in examples:
        fields = [ex["id"], ex["answer"], ex["question"], ex["solution"]]
        h.update((json.dumps(fields, ensure_ascii=False) + "\n").encode("utf-8"))
    return h.hexdigest()[:16]


def ids_key(examples: Iterable[Mapping]) -> dict:
    """Which prompts a pool holds: sha256 of its sorted ids. The key of the train pool in check_pool_fingerprints:
    the same ids are compared (a changed question, answer or solution is caught), a stand-in pool in a test is not."""
    ids = sorted(ex["id"] for ex in examples)
    return {"ids": hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()[:16]}


def fingerprint_entry(examples: Sequence[Mapping], key: object) -> dict:
    """One pool's entry in data/pool_fingerprint_v2.json and in run_meta: both fingerprints, the size, and the key
    that says which pool it is (check_pool_fingerprints compares only entries with equal keys)."""
    return {"key": key, "n_prompts": len(examples), "fingerprint": pool_fingerprint(examples),
            "fingerprint_v2": pool_fingerprint_v2(examples)}


class PoolFingerprintError(ValueError):
    """A pool loaded now differs from the one data/pool_fingerprint_v2.json was computed from."""


def committed_pool_fingerprints(path: str | os.PathLike | None = None) -> dict | None:
    """data/pool_fingerprint_v2.json (scripts/pool_fingerprint.py), or None if it does not exist."""
    from critic_handoff.config import resolve_path

    path = resolve_path(path or POOL_FINGERPRINTS)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def check_pool_fingerprints(computed: Mapping[str, Mapping], committed: Mapping | None, *,
                            revisions: Mapping[str, str]) -> list[str]:
    """Compare the fingerprints of pools loaded now with the committed ones; raise PoolFingerprintError on a mismatch.

    ``computed`` maps a pool name of the committed file ("train_pool", "filtered_pool", "phaseA_pool") to
    {"fingerprint_v2", ...} plus a "key" that identifies what was loaded (the pool file's sha256, the excluded ids):
    a pool is compared only when its key equals the committed one, so a test or another pool file is not checked
    against values made for data/filtered_pool.jsonl. Nothing is compared when the dataset revisions differ from
    the committed file's (other pins name other rows). Returns the names that were compared."""
    if not committed:
        return []
    if dict(committed.get("dataset_revisions") or {}) != dict(revisions):
        return []
    checked, problems = [], []
    for name, now in computed.items():
        then = (committed.get("pools") or {}).get(name)
        if not then or then.get("key") != now.get("key"):
            continue
        checked.append(name)
        if then.get("fingerprint_v2") != now.get("fingerprint_v2"):
            problems.append(f"{name}: committed fingerprint_v2 {then.get('fingerprint_v2')}, loaded now "
                            f"{now.get('fingerprint_v2')} (v1 committed {then.get('fingerprint')}, now "
                            f"{now.get('fingerprint')})")
    if problems:
        raise PoolFingerprintError(
            f"the pool loaded now differs from {POOL_FINGERPRINTS}: {'; '.join(problems)}. The same pinned revisions "
            "gave other ids, questions, answers or reference solutions: a loader or library change (compare the "
            "datasets version recorded there). Find out why before training; scripts/pool_fingerprint.py --check "
            "recomputes it.")
    return checked


def load_train_pool(
    cfg: Mapping, eval_sets: Mapping[str, Sequence[Mapping]] | None = None
) -> tuple[list[dict], dict]:
    """GSM8K train + MATH train levels 3-5, deduplicated, after a hard contamination check.

    Returns (pool in load order, stats). Raises ContaminationError if any pool question is in MATH-500 or
    GSM8K test (normalized text).
    """
    math_examples, skipped = load_math_train(cfg)
    pool, dropped = drop_duplicate_questions(load_gsm8k(cfg, "train") + math_examples)
    if dropped:
        logger.info("dropped %d duplicate questions inside the train pool: %s", len(dropped), dropped[:10])
    contaminated = check_contamination(pool, eval_sets if eval_sets is not None else load_eval_sets(cfg))
    stats = {
        "n_prompts": len(pool),
        "by_source": dict(Counter(ex["source"] for ex in pool)),
        "math_rows_skipped": skipped,
        "duplicates_dropped": dropped,
        "contaminated": contaminated,
        "fingerprint": pool_fingerprint(pool),
    }
    logger.info("train pool: %d prompts %s (MATH rows skipped: %s)", len(pool), stats["by_source"], skipped)
    return pool, stats


# ----------------------------------------------------------------- pass-rate records (pass_rates.jsonl)


def pass_rate_record(
    ex: Mapping,
    rewards: Sequence[int],
    finish_reasons: Sequence[str | None],
    num_tokens: Sequence[int],
    shard: int,
    grade_statuses: Sequence[str] | None = None,
) -> dict:
    """One line of pass_rates.jsonl: p_hat = k/n over a prompt's n samples.

    Truncated samples (finish_reason "length") count like any other: one that boxed the right answer before
    being cut off is correct (README, "Decisions"). n_truncated_correct records how many of those there were.
    grade_statuses ("ok" | "timeout" | "crash" per sample, from GradingPool) give n_grading_timeouts/crashes;
    those samples scored 0.
    """
    n, k = len(rewards), int(sum(rewards))
    truncated = [fr == "length" for fr in finish_reasons]
    statuses = list(grade_statuses) if grade_statuses is not None else ["ok"] * n
    return {
        "id": ex["id"],
        "source": ex["source"],
        "level": ex["level"],
        "n": n,
        "k": k,
        "p_hat": k / n,
        "n_truncated": int(sum(truncated)),
        "n_truncated_correct": int(sum(bool(r) and t for r, t in zip(rewards, truncated))),
        "n_grading_timeouts": statuses.count("timeout"),
        "n_grading_crashes": statuses.count("crash"),
        "mean_tokens": float(sum(num_tokens) / len(num_tokens)),
        "shard": shard,
    }


def read_pass_rates(path: str | os.PathLike) -> dict[str, dict]:
    """id -> record. A malformed line (e.g. a write cut off by a crash) is skipped with a warning."""
    path = Path(path)
    records: dict[str, dict] = {}
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("%s:%d: ignoring malformed line", path.name, lineno)
                continue
            records[record["id"]] = record
    return records


def append_jsonl(path: str | os.PathLike, records: Sequence[Mapping]) -> None:
    """Append records in one fsync'ed write; a line cut off by an earlier crash cannot swallow the first one."""
    if not records:
        return
    payload = "".join(json.dumps(r) + "\n" for r in records).encode("utf-8")
    with open(path, "a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                payload = b"\n" + payload
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


# ------------------------------------------------------------------------------- filtered-pool rules


def keep_by_pass_rate(p_hat: float, filter_cfg: Mapping) -> bool:
    return filter_cfg["p_hat_min"] - _EPS <= p_hat <= filter_cfg["p_hat_max"] + _EPS


def build_filtered_pool(pass_rates: Iterable[Mapping], filter_cfg: Mapping, seed: int) -> dict[str, list[dict]]:
    """Apply the keep rule to pass-rate records.

    kept        = records with p_hat_min <= p_hat <= p_hat_max
    zero_sample = a seeded random sample of p_hat == 0 records, zero_fraction x len(kept) (rounded)
    pool        = kept + zero_sample, sorted by id

    Records are sorted by id before sampling, so the result does not depend on their input order.
    """
    records = sorted((dict(r) for r in pass_rates), key=lambda r: r["id"])
    kept = [r for r in records if keep_by_pass_rate(r["p_hat"], filter_cfg)]
    zeros = [r for r in records if r["p_hat"] <= _EPS and not keep_by_pass_rate(r["p_hat"], filter_cfg)]
    n_zero = min(len(zeros), math.floor(filter_cfg["zero_fraction"] * len(kept) + 0.5))
    zero_ids = {r["id"] for r in random.Random(seed).sample(zeros, n_zero)}
    zero_sample = [r for r in zeros if r["id"] in zero_ids]
    pool = sorted(kept + zero_sample, key=lambda r: r["id"])
    return {"kept": kept, "zero_sample": zero_sample, "pool": pool}


def recommended_layout(pool_size: int, filter_cfg: Mapping) -> dict:
    """Prompts x rollouts per step for a pool size; always ``sequences_per_step`` sequences per step."""
    sequences = filter_cfg["sequences_per_step"]
    for row in sorted(filter_cfg["layouts"], key=lambda r: -r["min_pool_size"]):
        if pool_size >= row["min_pool_size"]:
            prompts_per_step = row["prompts_per_step"]
            if sequences % prompts_per_step:
                raise ValueError(f"sequences_per_step={sequences} is not divisible by {prompts_per_step}")
            rollouts = sequences // prompts_per_step
            return {
                "layout": f"{prompts_per_step}x{rollouts}",
                "prompts_per_step": prompts_per_step,
                "rollouts_per_prompt": rollouts,
                "sequences_per_step": sequences,
                "pool_size": pool_size,
            }
    raise ValueError(f"no layout row matches pool size {pool_size}; add a row with min_pool_size: 0")


def split_heldout(pool: Sequence[Mapping], n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """(rest, heldout): a seeded sample of n records (independent of input order), both sorted by id."""
    ordered = sorted((dict(r) for r in pool), key=lambda r: r["id"])
    held_ids = {r["id"] for r in random.Random(seed).sample(ordered, min(n, len(ordered)))}
    return (
        [r for r in ordered if r["id"] not in held_ids],
        [r for r in ordered if r["id"] in held_ids],
    )
