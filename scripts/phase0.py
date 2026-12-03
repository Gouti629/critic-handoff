#!/usr/bin/env python
"""Phase 0 (inference only): is the experiment worth running, the training set, and step-0 baselines.

Stages. Each runs in its own process; outputs go to <run_dir> (default runs/phase0):
  teacher  (0a) seeded train prompts x (8 student + 8 teacher samples) -> teacher_check.parquet,
                summary_teacher.json: pass rates and gap by source, truncation, pass-gap gate
  kl       (0a) per-token forward KL(teacher || student) over the saved student rollouts
                -> kl_tokens.parquet, summary_kl.json: token-mean D, percentiles, answer/top-1% shares, gates
  eval          step-0 baseline, MATH-500 + GSM8K test mean@4 via eval-anything -> eval_step0/,
                summary_eval_step0.json   (--with_code_evals adds MBPP, only inside a sandbox)
  filter   (0b) whole train pool x 8 samples, sharded and resumable -> pass_rates.jsonl,
                filter_rollouts/shard_XXX.parquet, summary_filter.json (incl. recommended_layout)
  all           teacher -> kl -> stop if any gate fails (unless --ignore_gates) -> eval -> filter

Every stage writes its entry in run_meta.json and timing.json. With --hf_repo the run dir is pushed to a
private Hugging Face dataset repo after each stage (and after each filter shard).

usage: python scripts/phase0.py STAGE [--config configs/phase0.yaml] [--hf_repo USER/REPO] [key=value ...]
  e.g. python scripts/phase0.py all limit=20 run_dir=runs/smoke filter.shard_size=10 --ignore_gates
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from critic_handoff import data, grading, prompts, runmeta
from critic_handoff.config import DEFAULT_CONFIG, ConfigError, derive_seed, load_config, resolve_path

logger = logging.getLogger("phase0")

SCRIPTS_DIR = Path(__file__).resolve().parent
STAGES = ("teacher", "kl", "eval", "filter")

TEACHER_CHECK = "teacher_check.parquet"
SUMMARY_TEACHER = "summary_teacher.json"
KL_TOKENS = "kl_tokens.parquet"
SUMMARY_KL = "summary_kl.json"
EVAL_DIR = "eval_step0"
SUMMARY_EVAL = "summary_eval_step0.json"
PASS_RATES = "pass_rates.jsonl"
ROLLOUT_DIR = "filter_rollouts"
SUMMARY_FILTER = "summary_filter.json"
_SHARD_RE = re.compile(r"shard_(\d+)\.parquet")


@dataclass
class Ctx:
    cfg: dict
    config_path: str
    overrides: list
    run_dir: Path
    args: argparse.Namespace

    @property
    def limit(self) -> int | None:
        return self.cfg.get("limit")

    @property
    def seed(self) -> int:
        return int(self.cfg["sampling"]["seed"])


# ---------------------------------------------------------------------------------------------- helpers


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _rate(num: float, den: float) -> float | None:
    return num / den if den else None


def _gate(value: float | None, threshold: float, op: str) -> dict:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        passed = False
    else:
        passed = value >= threshold if op == ">=" else value <= threshold
    return {"value": value, "threshold": threshold, "op": op, "passed": bool(passed)}


def grade_nested(
    pool, outputs: Sequence[Sequence[Mapping]], examples: Sequence[Mapping]
) -> tuple[list[list[int]], list[list[str]]]:
    """Grade every sample of every prompt in the GradingPool; (rewards, statuses) shaped like ``outputs``."""
    texts = [s["text"] for samples in outputs for s in samples]
    answers = [ex["answer"] for ex, samples in zip(examples, outputs) for _ in samples]
    flat = pool.grade_many(texts, answers, detail=True)
    rewards, statuses, i = [], [], 0
    for samples in outputs:
        chunk = flat[i : i + len(samples)]
        rewards.append([score for score, _ in chunk])
        statuses.append([status for _, status in chunk])
        i += len(samples)
    return rewards, statuses


def prompt_fits(prompt_len: int, cfg: Mapping) -> bool:
    """True if the prompt leaves room for a full max_new_tokens completion within max_model_len."""
    return prompt_len + cfg["sampling"]["max_new_tokens"] <= cfg["engine"]["max_model_len"]


def check_prompt_lengths(prompt_ids: Sequence[Sequence[int]], examples: Sequence[Mapping], cfg: Mapping) -> None:
    max_len = cfg["engine"]["max_model_len"]
    too_long = [ex["id"] for ids, ex in zip(prompt_ids, examples) if len(ids) >= max_len]
    if too_long:
        raise SystemExit(f"{len(too_long)} prompts are >= max_model_len={max_len} tokens: {too_long[:10]}")
    short_budget = [ex["id"] for ids, ex in zip(prompt_ids, examples) if not prompt_fits(len(ids), cfg)]
    if short_budget:
        logger.warning("%d prompts leave less than max_new_tokens before max_model_len (generation will be cut "
                       "at max_model_len): %s", len(short_budget), short_budget[:10])


def token_budget_batches(lengths: Sequence[tuple[int, int]], max_tokens: int, max_batch: int) -> list[list[int]]:
    """Group item indices, shortest first, so batch_size * (max prompt + max completion) <= max_tokens."""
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


def write_parquet_atomic(table, path: Path) -> None:
    import pyarrow.parquet as pq

    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------- 0a: teacher


def _teacher_schema():
    import pyarrow as pa

    ints, strs = pa.list_(pa.int32()), pa.list_(pa.string())
    return pa.schema([
        ("prompt_id", pa.string()), ("source", pa.string()), ("level", pa.int32()),
        ("question", pa.string()), ("answer", pa.string()),
        ("student_pass", pa.float64()), ("teacher_pass", pa.float64()),
        ("student_trunc", pa.float64()), ("teacher_trunc", pa.float64()),
        ("student_trunc_correct", pa.float64()), ("teacher_trunc_correct", pa.float64()),
        ("student_rewards", pa.list_(pa.int8())), ("teacher_rewards", pa.list_(pa.int8())),
        ("student_num_tokens", ints), ("teacher_num_tokens", ints),
        ("student_finish_reasons", strs), ("teacher_finish_reasons", strs),
        ("student_grade_status", strs), ("teacher_grade_status", strs),
        ("student_texts", strs), ("teacher_texts", strs),
        ("student_prompt_ids", ints), ("teacher_prompt_ids", ints),
        ("rollout_token_ids", ints), ("rollout_reward", pa.int8()), ("rollout_finish_reason", pa.string()),
    ])


def teacher_row(ex, s_prompt, t_prompt, s_samples, t_samples, s_rewards, t_rewards, s_status, t_status) -> dict:
    def trunc(samples):
        return sum(s["finish_reason"] == "length" for s in samples) / len(samples)

    def trunc_correct(samples, rewards):  # cut off at max_new_tokens but already boxed the right answer
        return sum(s["finish_reason"] == "length" and bool(r) for s, r in zip(samples, rewards)) / len(samples)

    return {
        "prompt_id": ex["id"], "source": ex["source"], "level": ex["level"],
        "question": ex["question"], "answer": ex["answer"],
        "student_pass": _mean(s_rewards), "teacher_pass": _mean(t_rewards),
        "student_trunc": trunc(s_samples), "teacher_trunc": trunc(t_samples),
        "student_trunc_correct": trunc_correct(s_samples, s_rewards),
        "teacher_trunc_correct": trunc_correct(t_samples, t_rewards),
        "student_rewards": list(s_rewards), "teacher_rewards": list(t_rewards),
        "student_num_tokens": [len(s["token_ids"]) for s in s_samples],
        "teacher_num_tokens": [len(s["token_ids"]) for s in t_samples],
        "student_finish_reasons": [s["finish_reason"] for s in s_samples],
        "teacher_finish_reasons": [s["finish_reason"] for s in t_samples],
        "student_grade_status": list(s_status),  # "ok" | "timeout" | "crash" (the latter two scored 0)
        "teacher_grade_status": list(t_status),
        "student_texts": [s["text"] for s in s_samples],
        "teacher_texts": [s["text"] for s in t_samples],
        "student_prompt_ids": list(s_prompt), "teacher_prompt_ids": list(t_prompt),
        # The first student sample is the rollout the kl stage scores under both prompts.
        "rollout_token_ids": list(s_samples[0]["token_ids"]),
        "rollout_reward": int(s_rewards[0]),
        "rollout_finish_reason": s_samples[0]["finish_reason"],
    }


def summarize_teacher(rows: Sequence[Mapping], gates: Mapping) -> dict:
    groups = {
        "all": list(rows),
        "gsm8k": [r for r in rows if r["source"] == "gsm8k"],
        "math": [r for r in rows if r["source"] == "math"],
    }
    by_source = {}
    for name, rs in groups.items():
        if not rs:
            by_source[name] = {"n_prompts": 0}
            continue
        sp = _mean([r["student_pass"] for r in rs])
        tp = _mean([r["teacher_pass"] for r in rs])
        diffs = [100.0 * (r["teacher_pass"] - r["student_pass"]) for r in rs]
        mean_diff = _mean(diffs)
        stderr = (
            math.sqrt(sum((d - mean_diff) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs))
            if len(diffs) > 1 else None
        )
        by_source[name] = {
            "n_prompts": len(rs),
            "student_pass": sp,
            "teacher_pass": tp,
            "gap_points": 100.0 * (tp - sp),
            "gap_stderr_points": stderr,
            "student_trunc": _mean([r["student_trunc"] for r in rs]),
            "teacher_trunc": _mean([r["teacher_trunc"] for r in rs]),
            # truncated yet scored 1: how much each pass rate would drop if truncation scored 0
            "student_trunc_correct": _mean([r["student_trunc_correct"] for r in rs]),
            "teacher_trunc_correct": _mean([r["teacher_trunc_correct"] for r in rs]),
            "student_mean_tokens": _mean([t for r in rs for t in r["student_num_tokens"]]),
            "teacher_mean_tokens": _mean([t for r in rs for t in r["teacher_num_tokens"]]),
        }
    gap = by_source["all"].get("gap_points")
    gate = _gate(gap, gates["min_pass_gap_points"], ">=")
    return {"by_source": by_source, "gates": {"pass_gap_points": gate}, "passed": gate["passed"]}


def stage_teacher(ctx: Ctx) -> dict:
    import pyarrow as pa

    from critic_handoff import rollout

    cfg, seed = ctx.cfg, ctx.seed
    tc = cfg["teacher_check"]
    pool, pool_stats = data.load_train_pool(cfg)
    n_prompts = min(tc["num_prompts"], len(pool), ctx.limit or len(pool))

    # The grading workers start first; their start-up overlaps engine loading. One pool for both gradings.
    with grading.GradingPool(cfg) as grader:
        llm = rollout.make_llm(cfg)
        tok = llm.get_tokenizer()
        # Seeded order over the pool; take prompts whose teacher prompt leaves a full max_new_tokens budget,
        # so student and teacher are compared at the same generation length.
        candidates = list(pool)
        random.Random(derive_seed(seed, "teacher_check", "prompts")).shuffle(candidates)
        examples, s_ids, t_ids, skipped_long = [], [], [], []
        for ex in candidates:
            if len(examples) == n_prompts:
                break
            t = prompts.encode(prompts.teacher_messages(ex["question"], ex["solution"]), tok)
            if not prompt_fits(len(t), cfg):
                skipped_long.append(ex["id"])
                continue
            examples.append(ex)
            t_ids.append(t)
            s_ids.append(prompts.encode(prompts.student_messages(ex["question"]), tok))
        if skipped_long:
            logger.warning("skipped %d prompts whose teacher prompt is too long: %s", len(skipped_long),
                           skipped_long)
        if not examples:
            raise SystemExit("teacher check: no prompt leaves room for max_new_tokens within max_model_len")
        prompts.check_thinking_off(tok.decode(s_ids[0]))
        prompts.check_thinking_off(tok.decode(t_ids[0]))

        k = tc["samples_per_prompt"]
        s_out = rollout.sample(llm, s_ids, cfg, n=k,
                               seed=[derive_seed(seed, "teacher_check", "student", ex["id"]) for ex in examples])
        t_out = rollout.sample(llm, t_ids, cfg, n=k,
                               seed=[derive_seed(seed, "teacher_check", "teacher", ex["id"]) for ex in examples])
        s_rewards, s_status = grade_nested(grader, s_out, examples)
        t_rewards, t_status = grade_nested(grader, t_out, examples)
        grading_counts = grader.counts()

    rows = [teacher_row(*args) for args in zip(examples, s_ids, t_ids, s_out, t_out, s_rewards, t_rewards,
                                                s_status, t_status)]
    write_parquet_atomic(pa.Table.from_pylist(rows, schema=_teacher_schema()), ctx.run_dir / TEACHER_CHECK)

    summary = summarize_teacher(rows, cfg["gates"])
    summary.update({
        "samples_per_prompt": k,
        "skipped_long_teacher_prompts": skipped_long,
        "train_pool": pool_stats,
        "generation": {"student": s_out.stats, "teacher": t_out.stats},
        "grading_timeouts": grading_counts,  # {"graded", "timeouts", "crashes"}; those samples scored 0
    })
    runmeta.atomic_write_json(ctx.run_dir / SUMMARY_TEACHER, summary)
    for name, s in summary["by_source"].items():
        if s.get("n_prompts"):
            logger.info("teacher check [%s] n=%d student %.1f%% teacher %.1f%% gap %+.1f pts "
                        "(trunc %.1f%% / %.1f%%)", name, s["n_prompts"], 100 * s["student_pass"],
                        100 * s["teacher_pass"], s["gap_points"], 100 * s["student_trunc"], 100 * s["teacher_trunc"])
    logger.info("grading: %(graded)d graded, %(timeouts)d timeouts, %(crashes)d crashes", grading_counts)
    logger.info("pass-gap gate: %s", "PASS" if summary["passed"] else "FAIL")

    new_tokens = s_out.stats["new_tokens"] + t_out.stats["new_tokens"]
    seconds = s_out.stats["seconds"] + t_out.stats["seconds"]
    return {"new_tokens": new_tokens, "generation_seconds": round(seconds, 1),
            "new_tokens_per_s": round(new_tokens / seconds, 1) if seconds else 0.0}


# --------------------------------------------------------------------------------------------- 0a: kl


def summarize_kl(rollouts: Sequence[Mapping], gates: Mapping) -> dict:
    """rollouts: dicts with prompt_id, source, reward, truncated, D, r, answer (per-token arrays of equal length).

    A truncated rollout often never reaches its final \\boxed, so it has no answer tokens; the truncation counts
    are reported to read answer_share_of_D against.
    """
    import numpy as np

    if not rollouts:
        raise ValueError("no rollouts to summarize")
    D = np.concatenate([np.asarray(x["D"], dtype=np.float64) for x in rollouts])
    r = np.concatenate([np.asarray(x["r"], dtype=np.float64) for x in rollouts])
    answer = np.concatenate([np.asarray(x["answer"], dtype=bool) for x in rollouts])
    correct = np.concatenate([np.full(len(x["D"]), bool(x["reward"])) for x in rollouts])
    source = np.concatenate([np.full(len(x["D"]), x["source"], dtype=object) for x in rollouts])
    if D.size == 0:
        raise ValueError("rollouts contain no tokens")

    total = float(D.sum())
    top_k = max(1, math.ceil(0.01 * D.size))
    top_sum = float(np.partition(D, D.size - top_k)[D.size - top_k :].sum())
    p50, p90, p99 = (float(v) for v in np.percentile(D, [50, 90, 99]))
    answer_share = _rate(float(D[answer].sum()), total)

    def masked_mean(mask):
        return float(D[mask].mean()) if mask.any() else None

    by_source = {}
    for name in sorted(set(source.tolist())):
        m = source == name
        by_source[name] = {
            "n_tokens": int(m.sum()),
            "token_mean_D": float(D[m].mean()),
            "answer_share_of_D": _rate(float(D[m & answer].sum()), float(D[m].sum())),
        }

    summary = {
        "n_rollouts": len(rollouts),
        "n_tokens": int(D.size),
        "token_mean_D": float(D.mean()),
        "D_p50": p50,
        "D_p90": p90,
        "D_p99": p99,
        "D_max": float(D.max()),
        "answer_token_fraction": float(answer.mean()),
        "answer_share_of_D": answer_share,
        "top1pct_share_of_D": _rate(top_sum, total),
        "mean_D_correct": masked_mean(correct),
        "mean_D_wrong": masked_mean(~correct),
        "n_correct_rollouts": int(sum(bool(x["reward"]) for x in rollouts)),
        "n_wrong_rollouts": int(sum(not bool(x["reward"]) for x in rollouts)),
        "mean_r": float(r.mean()),
        "rollouts_without_boxed": int(sum(not any(x["answer"]) for x in rollouts)),
        "truncated_rollouts": int(sum(bool(x.get("truncated")) for x in rollouts)),
        "truncated_correct_rollouts": int(sum(bool(x.get("truncated")) and bool(x["reward"]) for x in rollouts)),
        "by_source": by_source,
    }
    gate_results = {
        "mean_token_kl": _gate(summary["token_mean_D"], gates["min_mean_token_kl"], ">="),
        "answer_kl_share": _gate(answer_share, gates["max_answer_kl_share"], "<="),
    }
    summary["gates"] = gate_results
    summary["passed"] = all(g["passed"] for g in gate_results.values())
    return summary


def kl_tokens_table(rollouts: Sequence[Mapping]):
    import numpy as np
    import pyarrow as pa

    lengths = [len(x["D"]) for x in rollouts]
    return pa.table({
        "prompt_id": pa.array([x["prompt_id"] for x, n in zip(rollouts, lengths) for _ in range(n)], pa.string()),
        "source": pa.array([x["source"] for x, n in zip(rollouts, lengths) for _ in range(n)], pa.string()),
        "t": pa.array(np.concatenate([np.arange(n, dtype=np.int32) for n in lengths]), pa.int32()),
        "token_id": pa.array(np.concatenate([np.asarray(x["token_ids"], dtype=np.int32) for x in rollouts]),
                             pa.int32()),
        "D": pa.array(np.concatenate([np.asarray(x["D"], dtype=np.float32) for x in rollouts]), pa.float32()),
        "r": pa.array(np.concatenate([np.asarray(x["r"], dtype=np.float32) for x in rollouts]), pa.float32()),
        "is_answer": pa.array(np.concatenate([np.asarray(x["answer"], dtype=bool) for x in rollouts]), pa.bool_()),
        "reward": pa.array(np.concatenate([np.full(n, int(x["reward"]), dtype=np.int8)
                                           for x, n in zip(rollouts, lengths)]), pa.int8()),
    })


def stage_kl(ctx: Ctx) -> dict:
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    from critic_handoff import platform as chplatform
    from critic_handoff import scoring

    cfg = ctx.cfg
    src = ctx.run_dir / TEACHER_CHECK
    if not src.exists():
        raise SystemExit(f"{src} not found: run the teacher stage first")
    columns = ["prompt_id", "source", "student_prompt_ids", "teacher_prompt_ids", "rollout_token_ids",
               "rollout_reward", "rollout_finish_reason"]
    rows = pq.read_table(src, columns=columns).to_pylist()

    device = chplatform.device()
    if device == "cpu":
        logger.warning("no GPU visible: scoring on CPU will be very slow")
    logger.info("kl: %d rollouts on %s (%s, %s)", len(rows), device, chplatform.backend(), chplatform.gpu_name())
    model = scoring.load_model(cfg, device)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    prompts.check_thinking_off(tokenizer.decode(rows[0]["student_prompt_ids"]))

    kc = cfg["kl"]
    lengths = [(max(len(r["student_prompt_ids"]), len(r["teacher_prompt_ids"])), len(r["rollout_token_ids"]))
               for r in rows]
    batches = token_budget_batches(lengths, kc["max_tokens_per_batch"], kc["max_batch_size"])
    per_rollout: list = [None] * len(rows)
    start = time.perf_counter()
    with torch.inference_mode():
        for b, idx in enumerate(batches, 1):
            completions = [rows[i]["rollout_token_ids"] for i in idx]
            s_logits, mask = scoring.completion_logits(model, [rows[i]["student_prompt_ids"] for i in idx],
                                                       completions)
            t_logits, _ = scoring.completion_logits(model, [rows[i]["teacher_prompt_ids"] for i in idx],
                                                    completions)
            targets = scoring.completion_targets(completions, device=mask.device)
            D, r = scoring.per_token_fkl(s_logits, t_logits, mask, targets=targets, chunk_size=kc["chunk_size"])
            D, r = D.cpu().numpy(), r.cpu().numpy()
            for j, i in enumerate(idx):
                n = len(completions[j])
                per_rollout[i] = (D[j, :n].copy(), r[j, :n].copy())
            del s_logits, t_logits, mask, targets
            if b % 10 == 0 or b == len(batches):
                logger.info("kl: batch %d/%d", b, len(batches))
    seconds = time.perf_counter() - start

    rollouts = []
    for row, (D, r) in zip(rows, per_rollout):
        rollouts.append({
            "prompt_id": row["prompt_id"], "source": row["source"], "reward": int(row["rollout_reward"]),
            "truncated": row["rollout_finish_reason"] == "length",
            "token_ids": row["rollout_token_ids"], "D": D, "r": r,
            "answer": scoring.answer_token_mask(row["rollout_token_ids"], tokenizer),
        })
    write_parquet_atomic(kl_tokens_table(rollouts), ctx.run_dir / KL_TOKENS)

    summary = summarize_kl(rollouts, cfg["gates"])
    n_tokens = summary["n_tokens"]
    summary["scoring"] = {"forward_seconds": round(seconds, 1), "batches": len(batches),
                          "device": device, "backend": chplatform.backend()}
    runmeta.atomic_write_json(ctx.run_dir / SUMMARY_KL, summary)
    logger.info("kl: token-mean D %.4f nats (p50 %.4f, p99 %.3f), answer share %.3f, top-1%% share %.3f, "
                "mean r %.4f", summary["token_mean_D"], summary["D_p50"], summary["D_p99"],
                summary["answer_share_of_D"] or 0.0, summary["top1pct_share_of_D"] or 0.0, summary["mean_r"])
    for name, g in summary["gates"].items():
        logger.info("gate %s: %s (%s %s %s)", name, "PASS" if g["passed"] else "FAIL", g["value"], g["op"],
                    g["threshold"])
    return {"new_tokens": 0, "scored_tokens": n_tokens, "forward_seconds": round(seconds, 1),
            "scored_tokens_per_s": round(n_tokens / seconds, 1) if seconds else 0.0}


# ------------------------------------------------------------------------------------------- eval


def stage_eval(ctx: Ctx) -> dict:
    from critic_handoff import evaluation

    cfg = ctx.cfg
    with_code = bool(getattr(ctx.args, "with_code_evals", False))
    configs = evaluation.load_eval_configs(cfg, with_code=with_code)
    sandbox = evaluation.ensure_code_sandbox(getattr(ctx.args, "sandbox", None)) if with_code else None

    out = evaluation.eval_checkpoint(cfg, adapter_path=None, eval_configs=configs,
                                     output_dir=ctx.run_dir / EVAL_DIR, limit=ctx.limit)
    results_path = Path(out["results_path"]) if out["results_path"] else None
    summary = {
        "step": 0,
        "adapter": None,
        "model": cfg["model"]["name"],
        "sampling": dict(cfg["sampling"]),
        "samples_per_prompt": cfg["eval"]["samples_per_prompt"],
        "limit": ctx.limit,
        "code_sandbox": sandbox,
        "results_file": str(results_path.relative_to(ctx.run_dir)) if results_path else None,
        "wall_seconds": round(out["wall_seconds"], 1),
        "model_revision": cfg["model"]["revision"],
        "dataset_revisions": out.get("dataset_revisions"),
        # math_verify scoring in the killable pool: {"scorer_calls", "timeouts", "crashes", "by_eval": {...}}
        "grading_timeouts": out.get("grading"),
        "evals": out["summary"],
    }
    runmeta.atomic_write_json(ctx.run_dir / SUMMARY_EVAL, summary)
    for name, e in summary["evals"].items():
        logger.info("eval %s: %s = %.4f (n=%s, stderr %s, truncation %s, truncated but correct %s)", name,
                    e["metric"], e["score"], e["n"], e.get("stderr"), e.get("truncation_rate"),
                    e.get("truncated_correct_rate"))
    logger.info("eval grading: %s", out.get("grading"))
    tokens = sum(e.get("generated_tokens") or 0 for e in out["summary"].values())
    seconds = sum(e.get("generation_seconds") or 0.0 for e in out["summary"].values())
    return {"new_tokens": tokens, "generation_seconds": round(seconds, 1),
            "new_tokens_per_s": round(tokens / seconds, 1) if seconds else 0.0}


# ------------------------------------------------------------------------------------------ 0b: filter


def _rollout_schema():
    import pyarrow as pa

    return pa.schema([
        ("prompt_id", pa.string()), ("sample_idx", pa.int32()),
        ("completion_token_ids", pa.list_(pa.int32())), ("text", pa.string()),
        ("reward", pa.int8()), ("finish_reason", pa.string()), ("num_tokens", pa.int32()),
        ("grade_status", pa.string()),  # "ok" | "timeout" | "crash" (the latter two scored 0)
    ])


def next_shard_index(rollout_dir: Path) -> int:
    indices = [int(m.group(1)) for p in rollout_dir.glob("shard_*.parquet") if (m := _SHARD_RE.fullmatch(p.name))]
    return max(indices) + 1 if indices else 0


def reconcile_pass_rates(pass_path: Path, rollout_dir: Path, by_id: Mapping[str, Mapping]) -> int:
    """Recover pass-rate records for prompts whose shard parquet was written but whose pass_rates.jsonl
    lines were not (a crash between the two writes). Returns the number of recovered prompts."""
    import pyarrow.parquet as pq

    done = data.read_pass_rates(pass_path)
    recovered: list[dict] = []
    for path in sorted(rollout_dir.glob("shard_*.parquet")):
        match = _SHARD_RE.fullmatch(path.name)
        if not match:
            continue
        cols = ["prompt_id", "sample_idx", "reward", "finish_reason", "num_tokens", "grade_status"]
        groups: dict[str, list[dict]] = {}
        for row in pq.read_table(path, columns=cols).to_pylist():
            groups.setdefault(row["prompt_id"], []).append(row)
        for pid, rows in groups.items():
            if pid in done or pid not in by_id:
                continue
            rows.sort(key=lambda r: r["sample_idx"])
            record = data.pass_rate_record(by_id[pid], [r["reward"] for r in rows],
                                           [r["finish_reason"] for r in rows], [r["num_tokens"] for r in rows],
                                           int(match.group(1)), [r["grade_status"] for r in rows])
            recovered.append(record)
            done[pid] = record
    if recovered:
        logger.warning("recovered %d pass-rate records from shard files", len(recovered))
        data.append_jsonl(pass_path, recovered)
    return len(recovered)


def summarize_filter(records: Sequence[Mapping], cfg: Mapping, pool_stats: Mapping | None = None) -> dict:
    fc = cfg["filter"]
    zero_seed = derive_seed(int(cfg["sampling"]["seed"]), "filter", "zero_sample")
    pools = data.build_filtered_pool(records, fc, zero_seed)
    layout = data.recommended_layout(len(pools["pool"]), fc)

    def by_source(rs):
        return dict(sorted(Counter(r["source"] for r in rs).items()))

    hist = Counter((r["k"], r["n"]) for r in records)
    ns = sorted({r["n"] for r in records}) or [fc["samples_per_prompt"]]
    histogram = {f"{k}/{n}": hist.get((k, n), 0) for n in ns for k in range(n + 1)}
    total_samples = sum(r["n"] for r in records)
    return {
        "n_prompts": len(records),
        "samples_per_prompt": fc["samples_per_prompt"],
        "p_hat_histogram": histogram,
        "p_hat_0": sum(1 for r in records if r["k"] == 0),
        "p_hat_1": sum(1 for r in records if r["k"] == r["n"]),
        "prompts_by_source": by_source(records),
        "kept": {"total": len(pools["kept"]), "by_source": by_source(pools["kept"])},
        "zero_sample": {"total": len(pools["zero_sample"]), "by_source": by_source(pools["zero_sample"])},
        "final_pool": {"total": len(pools["pool"]), "by_source": by_source(pools["pool"])},
        "truncation_rate": _rate(sum(r["n_truncated"] for r in records), total_samples),
        # truncated yet scored 1 (kept as correct, README "Decisions"): the mean p_hat drop under an R=0 rule
        "truncated_correct_rate": _rate(sum(r.get("n_truncated_correct", 0) for r in records), total_samples),
        # grading jobs killed after grading.timeout_s or lost to a worker crash; those samples scored 0
        "grading_timeouts": {"graded": total_samples,
                             "timeouts": sum(r.get("n_grading_timeouts", 0) for r in records),
                             "crashes": sum(r.get("n_grading_crashes", 0) for r in records)},
        "mean_tokens": _rate(sum(r["mean_tokens"] * r["n"] for r in records), total_samples),
        "keep_rule": {"p_hat_min": fc["p_hat_min"], "p_hat_max": fc["p_hat_max"],
                      "zero_fraction": fc["zero_fraction"], "zero_sample_seed": zero_seed},
        "recommended_layout": layout,
        "train_pool": dict(pool_stats) if pool_stats else None,
    }


def stage_filter(ctx: Ctx) -> dict:
    import pyarrow as pa

    from critic_handoff import rollout

    cfg, seed, run_dir = ctx.cfg, ctx.seed, ctx.run_dir
    fc = cfg["filter"]
    pool, pool_stats = data.load_train_pool(cfg)
    order = list(pool)
    random.Random(derive_seed(seed, "filter", "order")).shuffle(order)
    if ctx.limit:
        order = order[: ctx.limit]
    by_id = {ex["id"]: ex for ex in order}

    rollout_dir = run_dir / ROLLOUT_DIR
    rollout_dir.mkdir(parents=True, exist_ok=True)
    pass_path = run_dir / PASS_RATES
    recovered = reconcile_pass_rates(pass_path, rollout_dir, by_id)
    done = data.read_pass_rates(pass_path)
    todo = [ex for ex in order if ex["id"] not in done]
    logger.info("filter: %d prompts, %d already done, %d to sample", len(order), len(order) - len(todo), len(todo))

    totals = {"new_tokens": 0, "generation_seconds": 0.0, "prompts_sampled": 0, "shards_written": 0,
              "prompts_done_before": len(order) - len(todo), "recovered_from_shards": recovered}
    if todo:
        # One grading pool for every shard; its workers start while the engine loads.
        with grading.GradingPool(cfg) as grader:
            llm = rollout.make_llm(cfg)
            tok = llm.get_tokenizer()
            k = fc["samples_per_prompt"]
            size = fc["shard_size"]
            shard_idx = next_shard_index(rollout_dir)
            n_shards = math.ceil(len(todo) / size)
            for j, begin in enumerate(range(0, len(todo), size), 1):
                shard = todo[begin : begin + size]
                ids = [prompts.encode(prompts.student_messages(ex["question"]), tok) for ex in shard]
                if j == 1:
                    prompts.check_thinking_off(tok.decode(ids[0]))
                check_prompt_lengths(ids, shard, cfg)
                outs = rollout.sample(llm, ids, cfg, n=k,
                                      seed=[derive_seed(seed, "filter", "sample", ex["id"]) for ex in shard])
                rewards, statuses = grade_nested(grader, outs, shard)

                rows, records = [], []
                for ex, samples, rs, sts in zip(shard, outs, rewards, statuses):
                    for i, (s, reward, status) in enumerate(zip(samples, rs, sts)):
                        rows.append({"prompt_id": ex["id"], "sample_idx": i, "completion_token_ids": s["token_ids"],
                                     "text": s["text"], "reward": reward, "finish_reason": s["finish_reason"],
                                     "num_tokens": len(s["token_ids"]), "grade_status": status})
                    records.append(data.pass_rate_record(ex, rs, [s["finish_reason"] for s in samples],
                                                         [len(s["token_ids"]) for s in samples], shard_idx, sts))
                # Rollouts first, then pass rates: a crash in between is repaired by reconcile_pass_rates.
                write_parquet_atomic(pa.Table.from_pylist(rows, schema=_rollout_schema()),
                                     rollout_dir / f"shard_{shard_idx:03d}.parquet")
                data.append_jsonl(pass_path, records)

                totals["new_tokens"] += outs.stats["new_tokens"]
                totals["generation_seconds"] += outs.stats["seconds"]
                totals["prompts_sampled"] += len(shard)
                totals["shards_written"] += 1
                logger.info("filter: shard %03d (%d/%d) %d prompts, mean p_hat %.3f, %.0f new tokens/s, "
                            "grading so far %s", shard_idx, j, n_shards, len(shard),
                            _mean([r["p_hat"] for r in records]), outs.stats["new_tokens_per_s"], grader.counts())
                hub_push(ctx, f"phase0 filter shard {shard_idx:03d}")
                shard_idx += 1

    records = [rec for pid, rec in data.read_pass_rates(pass_path).items() if pid in by_id]
    if len(records) != len(by_id):
        raise RuntimeError(f"pass_rates.jsonl covers {len(records)} of {len(by_id)} prompts")
    summary = summarize_filter(records, cfg, pool_stats)
    runmeta.atomic_write_json(run_dir / SUMMARY_FILTER, summary)
    layout = summary["recommended_layout"]
    logger.info("filter: kept %d, + %d p_hat=0 -> final pool %d -> layout %s; p_hat=0: %d, p_hat=1: %d, "
                "truncation %.2f%% (truncated but correct %.2f%%)", summary["kept"]["total"],
                summary["zero_sample"]["total"], summary["final_pool"]["total"], layout["layout"], summary["p_hat_0"],
                summary["p_hat_1"], 100 * (summary["truncation_rate"] or 0.0),
                100 * (summary["truncated_correct_rate"] or 0.0))
    logger.info("filter grading: %(graded)d graded, %(timeouts)d timeouts, %(crashes)d crashes",
                summary["grading_timeouts"])
    seconds = totals["generation_seconds"]
    totals["generation_seconds"] = round(seconds, 1)
    totals["new_tokens_per_s"] = round(totals["new_tokens"] / seconds, 1) if seconds else 0.0
    return totals


# ------------------------------------------------------------------------------------ hub, runner, all


def _hub(ctx: Ctx, action: str, *extra: str) -> int:
    cmd = [sys.executable, str(SCRIPTS_DIR / "hub_sync.py"), action, "--repo", ctx.args.hf_repo, *extra]
    return subprocess.call(cmd)


def hub_check(ctx: Ctx) -> None:
    if ctx.args.hf_repo and _hub(ctx, "check") != 0:
        raise SystemExit(f"--hf_repo {ctx.args.hf_repo}: check failed (see above). Fix auth, or drop --hf_repo.")


def hub_push(ctx: Ctx, message: str) -> None:
    if not getattr(ctx.args, "hf_repo", None):
        return
    if _hub(ctx, "push", "--path", str(ctx.run_dir), "--message", message) != 0:
        logger.warning("hub push failed; results are still on local disk in %s", ctx.run_dir)


STAGE_FUNCS = {"teacher": stage_teacher, "kl": stage_kl, "eval": stage_eval, "filter": stage_filter}


def run_stage(ctx: Ctx, name: str) -> int:
    from critic_handoff.platform import platform_info

    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    hub_check(ctx)
    # Platform info is recorded when the stage ends: reading the GPU name initializes CUDA/HIP, which must not
    # happen in this process before vLLM starts its engine.
    meta = runmeta.collect(ctx.cfg, stage=name, config_path=ctx.config_path, overrides=ctx.overrides,
                           with_platform=False)
    meta["status"] = "running"
    runmeta.write_stage_meta(ctx.run_dir, meta)
    start = time.time()
    try:
        timing = STAGE_FUNCS[name](ctx) or {}
    except BaseException as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:2000], finished_at=runmeta.now_iso(),
                    platform=platform_info())
        runmeta.write_stage_meta(ctx.run_dir, meta)
        hub_push(ctx, f"phase0 {name} failed")
        raise
    entry = {"wall_seconds": round(time.time() - start, 1), **timing, "finished_at": runmeta.now_iso()}
    runmeta.update_timing(ctx.run_dir, name, entry)
    meta.update(status="done", finished_at=entry["finished_at"], wall_seconds=entry["wall_seconds"],
                platform=platform_info())
    runmeta.write_stage_meta(ctx.run_dir, meta)
    hub_push(ctx, f"phase0 {name} done")
    logger.info("stage %s done in %.1f min; outputs in %s", name, entry["wall_seconds"] / 60, ctx.run_dir)
    return 0


def gate_failures(run_dir: Path) -> list[str]:
    failures = []
    for name in (SUMMARY_TEACHER, SUMMARY_KL):
        summary = runmeta.read_json(run_dir / name)
        if summary is None:
            failures.append(f"{name} is missing")
            continue
        for gate_name, g in summary.get("gates", {}).items():
            if not g.get("passed"):
                failures.append(f"{gate_name}: {g.get('value')} (needs {g.get('op')} {g.get('threshold')})")
    return failures


def stage_all(ctx: Ctx) -> int:
    args = ctx.args
    common = ["--config", ctx.config_path, *ctx.overrides]
    if args.hf_repo:
        common += ["--hf_repo", args.hf_repo]

    def child(stage: str, *extra: str) -> None:
        cmd = [sys.executable, str(Path(__file__).resolve()), stage, *common, *extra]
        logger.info("=== %s: %s", stage, " ".join(cmd))
        code = subprocess.call(cmd)
        if code != 0:
            logger.error("stage %s failed with exit code %d", stage, code)
            raise SystemExit(code)

    child("teacher")
    child("kl")
    failures = gate_failures(ctx.run_dir)
    if failures:
        logger.error("GATES FAILED:\n  %s", "\n  ".join(failures))
        if not args.ignore_gates:
            logger.error("stopping after kl. Rerun with --ignore_gates to continue to eval and filter.")
            return 3
        logger.warning("--ignore_gates: continuing to eval and filter")
    else:
        logger.info("all gates passed")
    eval_extra = ["--with_code_evals"] if args.with_code_evals else []
    if args.sandbox:
        eval_extra += ["--sandbox", args.sandbox]
    child("eval", *eval_extra)
    child("filter")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides, e.g. limit=20")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config file (default {DEFAULT_CONFIG})")
    parser.add_argument("--hf_repo", default=None,
                        help="private HF dataset repo (user/name): push the run dir after each stage")
    parser.add_argument("--ignore_gates", action="store_true", help="all: continue past failed gates")
    parser.add_argument("--with_code_evals", action="store_true",
                        help="eval: also run MBPP (executes model code; requires a sandbox)")
    parser.add_argument("--sandbox", choices=("docker", "bwrap"), default=None,
                        help="sandbox for --with_code_evals (default: bubblewrap if it works, else refuse)")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_intermixed_args(argv)
    bad = [o for o in args.overrides if "=" not in o]
    if bad:
        parser.error(f"overrides must look like key=value: {bad}")
    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as exc:
        parser.error(str(exc))
    ctx = Ctx(cfg=cfg, config_path=args.config, overrides=list(args.overrides),
              run_dir=resolve_path(cfg["run_dir"]), args=args)
    if args.stage == "all":
        return stage_all(ctx)
    return run_stage(ctx, args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
