"""Phase A: on-policy self-distillation (OPSD) of Qwen3-1.7B with a LoRA policy, arms van and sq (losses.py).

One frozen bf16 base model on one GPU plays both roles:
  student/policy = base + LoRA adapter (PEFT, fp32 LoRA weights), prompted with the question;
  teacher        = the same model with the adapter disabled, prompted with the question and the reference
                   solution (prompts.teacher_messages). It never generates; it scores the student's tokens.
Both prompts are rendered with Qwen3's thinking mode off, unless train.teacher_thinking is set: the teacher's then
ends with the bare assistant header (thinking on, as the official OPSD recipe's default) and the student's own
tokens follow it directly; the student still samples with thinking off. Such a run is <arm>-tthink-s<seed>.
Rollouts come from vLLM in the same process (rollout.make_llm(enable_lora=True), engine.gpu_memory_utilization
0.40, no sleep mode), which serves the current adapter from run_dir/adapter_current/.

Step s = 0 .. steps-1. Outputs number steps from 1: "step k" is the policy after k updates. The metrics row of
step k describes the update made from rollouts/step_{k-1}.parquet, which the policy after k-1 updates sampled
(the row's rollout_step).
  1. save the adapter to adapter_current/ (rollout.lora_request gives vLLM a new adapter id per weights)
  2. P prompts x G rollouts, with vLLM's sampled-token log-probs
  3. grade every rollout in one long-lived GradingPool (reward 0/1; truncated completions graded as they are)
  4. micro-batches by token budget (batching.token_budget_batches)
  5. teacher logits (adapter off, no_grad) and student logits (adapter on, grad) -> losses.opsd_backward (sq:
     weights capped at train.sq_weight_cap_nats when set)
  6. losses.finalize_grads -> clip -> AdamW -> warmup scheduler -> zero_grad (train.stop_on_probe_rise, when set,
     stops the run on a probe_D rise or a non-finite loss / grad norm: state saved and pushed, exit code 3)
  7. rollouts/step_XXXX.parquet, top_tokens.jsonl, metrics.jsonl
  8. adapters/, evals (evals.jsonl), fork_stepXXXX/, resume/ and Hub pushes on their schedules
Prompt order and rollout seeds depend on train.seed only, never on the arm, so van and sq runs with the same
seed see the same prompts with the same random streams (common random numbers).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from critic_handoff import batching, checkpoint, data, evaluation, grading, losses, prompts, rollout, runmeta, scoring
from critic_handoff import platform as chplatform
from critic_handoff.config import ConfigError, dataset_revisions, derive_seed, load_config, repo_root, resolve_path
from critic_handoff.config import revisions as config_revisions

logger = logging.getLogger("phaseA")

DEFAULT_CONFIG = "configs/phaseA.yaml"
STAGE = "phaseA"

ADAPTER_CURRENT = "adapter_current"
ADAPTERS_DIR = "adapters"
RESUME_DIR = "resume"
ROLLOUTS_DIR = "rollouts"
EVAL_DIR = "eval"
METRICS = "metrics.jsonl"
EVALS = "evals.jsonl"
TOP_TOKENS = "top_tokens.jsonl"
PROBE_SET = "probe_set.parquet"

ADAPTER_IDENTITY_ATOL = 1e-6  # step 0: adapter on (B = 0) vs adapter off, same student micro-batch
TIMING_KEYS = ("generate", "grade", "probe", "teacher", "student_fwd_bwd", "optimizer", "save", "eval", "push")
# Never uploaded: the per-step adapter copy, half-written or superseded directories, local W&B files.
HUB_EXCLUDE = (f"{ADAPTER_CURRENT}/**", "*.tmp/**", "**/*.tmp/**", "*.old/**", "**/*.old/**", "wandb/**")
# Settings a resume may change: none of them can change the trajectory beyond floating-point reduction order.
# Everything else, and PROMPT_VERSION, is in the config hash that a resume must match.
OPERATIONAL_KEYS = (
    "run_dir",                        # where the outputs go
    "train.steps",                    # run length: the warmup-then-constant LR and the prompt order ignore it
    "train.eval_steps",               # when evals run: an eval only reads the adapter and samples with its own seed
    "train.eval_limit",               # eval set size: evals never feed training
    "train.checkpoint_every",         # when adapters and resume states are saved: saving reads state, changes none
    "train.fork_step",                # which step's state is kept for Phase B: saving only
    "train.probe_every",              # probe_D / kl_to_base: no-grad forwards of stored rollouts, no RNG draws
    "train.probe_rollouts",           # how many stored rollouts the probe scores: measurement only
    "train.probe_flat_step",          # step of the LR-too-low warning: logging only
    "train.probe_flat_drop",          # threshold of the LR-too-low warning: logging only
    "train.sampler_gap_warn",         # threshold of the sampler-gap warning: logging only
    "train.top_tokens",               # rows of top_tokens.jsonl: logging only
    "train.top_tokens_context",       # context of top_tokens.jsonl: logging only
    "train.micro_batch_tokens",       # the micro-batch split: gradients are normalized after accumulation
    "train.gradient_checkpointing",   # recomputes the same forward during backward
    "train.chunk_size",               # fp32 loss chunks are summed: only the summation order changes
    "train.step0_eval",               # Phase 0's step-0 eval copied into evals.jsonl: reporting only
    "hub",                            # Hub pushes: upload only
    "grading.num_workers",            # worker count: each job's timeout starts when a worker picks it up
    "eval",                           # eval sets and settings: evals never feed training
    "engine.gpu_memory_utilization",  # vLLM's KV-cache budget: batch composition, so floating-point order only
    "train.stop_on_probe_rise",       # early-stop guard: decides when the run ends, never what a step computes
    "train.sampler_gap_stop",         # sampler-gap stop: decides whether a step's update happens at all, not how
    "train.probe_file",               # the shared probe set: no-grad forwards, measurement only
    "probe64",                        # how scripts/build_probe.py builds that file: never read by training
)
# Operational keys added after a5c1e99: its formula (config_hash_v1) leaves them out as it would have.
OPERATIONAL_SINCE_V1 = ("train.stop_on_probe_rise", "train.sampler_gap_stop", "train.probe_file", "probe64")
# Hashed only when set, i.e. not at the default given here (null, false): a config that leaves them at it hashes
# exactly like one written before they existed, so earlier runs still resume, while a set value (it changes the
# numbers) must match.
HASHED_WHEN_SET = {"train.sq_weight_cap_nats": None, "train.teacher_thinking": False}
PROBE_RISE_MIN_STEP = 21  # train.stop_on_probe_rise looks at probe steps (metrics row step) from here on
EXIT_EARLY_STOP = 3  # train_opsd.py's exit code when the early-stop guard stops a run
HASH_VERSION = 2  # recorded in resume states; a state without it predates it (see resume_point)
# a5c1e99's hash left out the whole grading section (grading.timeout_s changes rewards) and engine.extra_kwargs
# (any vllm.LLM argument, e.g. dtype or quantization). Both are hashed now; a resume state from before (no
# hash_version) continues only if its old hash matches and these settings equal its run's run_meta.json config.
OPERATIONAL_KEYS_V1 = (
    "run_dir", "train.steps", "train.eval_steps", "train.eval_limit", "train.checkpoint_every", "train.fork_step",
    "train.probe_every", "train.probe_rollouts", "train.probe_flat_step", "train.probe_flat_drop",
    "train.sampler_gap_warn", "train.top_tokens", "train.top_tokens_context", "train.micro_batch_tokens",
    "train.gradient_checkpointing", "train.chunk_size", "train.step0_eval", "hub", "grading", "eval",
    "engine.gpu_memory_utilization", "engine.extra_kwargs",
)
HASHED_SINCE_V2 = ("grading.timeout_s", "engine.extra_kwargs")
_INDEXED_RE = re.compile(r"(?:fork_)?step_?(\d+)(?:\.parquet)?(?:\.tmp|\.old)?")


class ResumeError(RuntimeError):
    """The run directory belongs to a different run, or its resume state cannot continue this one."""


class EarlyStopped(RuntimeError):
    """train.stop_on_probe_rise stopped the run: the state is saved; ``info`` says why (metrics row, run_meta)."""

    def __init__(self, message: str, info: Mapping):
        super().__init__(message)
        self.info = dict(info)


# ------------------------------------------------------------------------------------------------ config


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_config(cfg: Mapping) -> None:
    """Phase A checks on top of config.validate (which load_config already ran)."""
    tc, lc, hub = cfg.get("train"), cfg.get("lora"), cfg.get("hub")
    if not all(isinstance(x, Mapping) for x in (tc, lc, hub)):
        raise ConfigError("a Phase A config needs train, lora and hub sections (see configs/phaseA.yaml)")
    if tc.get("arm") not in losses.ARMS:
        raise ConfigError(f"train.arm must be one of {list(losses.ARMS)}, got {tc.get('arm')!r}")
    positive = ("steps", "prompts_per_step", "rollouts_per_prompt", "micro_batch_tokens", "chunk_size", "fork_step",
                "checkpoint_every", "probe_every", "probe_rollouts", "top_tokens")
    for key in (*positive, "seed", "warmup_steps", "probe_flat_step", "top_tokens_context"):
        low = 1 if key in positive else 0
        if not (_is_int(tc.get(key)) and tc[key] >= low):
            raise ConfigError(f"train.{key} must be an integer >= {low}, got {tc.get(key)!r}")
    for key in ("lr", "eps", "weight_decay", "grad_clip", "sampler_gap_warn", "probe_flat_drop"):
        if not _is_number(tc.get(key)):
            raise ConfigError(f"train.{key} must be a number, got {tc.get(key)!r} "
                              "(YAML reads 5e-6 as a string: write 5.0e-6)")
    if tc["lr"] <= 0 or tc["eps"] <= 0 or tc["grad_clip"] <= 0 or tc["weight_decay"] < 0:
        raise ConfigError("train.lr, train.eps and train.grad_clip must be > 0 and train.weight_decay >= 0")
    betas = tc.get("betas")
    if not (isinstance(betas, list) and len(betas) == 2 and all(_is_number(b) and 0 <= b < 1 for b in betas)):
        raise ConfigError(f"train.betas must be two numbers in [0, 1), got {betas!r}")
    if not isinstance(tc.get("gradient_checkpointing"), bool):
        raise ConfigError("train.gradient_checkpointing must be true or false")
    if not (isinstance(tc.get("eval_steps"), list) and all(_is_int(s) and s >= 1 for s in tc["eval_steps"])):
        raise ConfigError(f"train.eval_steps must be a list of steps >= 1, got {tc.get('eval_steps')!r}")
    if tc.get("eval_limit") is not None and not (_is_int(tc["eval_limit"]) and tc["eval_limit"] >= 1):
        raise ConfigError(f"train.eval_limit must be null or an integer >= 1, got {tc['eval_limit']!r}")
    for key in ("pool_file", "heldout_file", "step0_eval"):
        if not (isinstance(tc.get(key), str) and tc[key]):
            raise ConfigError(f"train.{key} must be a path")
    excluded = tc.get("exclude_ids")
    if not (isinstance(excluded, list) and all(isinstance(i, str) and i for i in excluded)):
        raise ConfigError(f"train.exclude_ids must be a list of prompt ids ([] for none), got {excluded!r}")
    repeated = sorted(i for i, n in Counter(excluded).items() if n > 1)
    if repeated:
        raise ConfigError(f"train.exclude_ids lists {repeated} more than once")
    tau = tc.get("sq_weight_cap_nats")
    if tau is not None:
        if not (_is_number(tau) and math.isfinite(tau) and tau > 0):
            raise ConfigError(f"train.sq_weight_cap_nats must be null (uncapped) or a number > 0 in nats (write "
                              f"1.40), got {tau!r}")
        if tc["arm"] != "sq":
            raise ConfigError(f"train.sq_weight_cap_nats caps the sq arm's weights; it must be null for "
                              f"train.arm={tc['arm']}")
    rise = tc.get("stop_on_probe_rise")
    if rise is not None and not (_is_number(rise) and math.isfinite(rise) and rise >= 0):
        raise ConfigError(f"train.stop_on_probe_rise must be null (off) or a fraction >= 0 (e.g. 0.10), got {rise!r}")
    if not isinstance(tc.get("teacher_thinking", False), bool):
        raise ConfigError(f"train.teacher_thinking must be true or false, got {tc.get('teacher_thinking')!r}")
    gap_stop = tc.get("sampler_gap_stop")
    if gap_stop is not None and not (_is_number(gap_stop) and math.isfinite(gap_stop) and gap_stop > 0):
        raise ConfigError(f"train.sampler_gap_stop must be null (off) or a number of nats > 0 (e.g. 0.05), got "
                          f"{gap_stop!r}")
    probe_file = tc.get("probe_file")
    if probe_file is not None and not (isinstance(probe_file, str) and probe_file):
        raise ConfigError(f"train.probe_file must be null (no shared probe) or a path, got {probe_file!r}")
    sequences = tc["prompts_per_step"] * tc["rollouts_per_prompt"]
    if sequences != cfg["filter"]["sequences_per_step"]:
        raise ConfigError(f"train.prompts_per_step x train.rollouts_per_prompt = {sequences}, but "
                          f"filter.sequences_per_step = {cfg['filter']['sequences_per_step']}")
    if not (_is_int(lc.get("r")) and lc["r"] >= 1 and _is_number(lc.get("alpha")) and lc["alpha"] > 0):
        raise ConfigError("lora.r must be an integer >= 1 and lora.alpha a number > 0")
    if not (_is_number(lc.get("dropout")) and 0 <= lc["dropout"] < 1):
        raise ConfigError(f"lora.dropout must be in [0, 1), got {lc.get('dropout')!r}")
    targets = lc.get("target_modules")
    if not (isinstance(targets, list) and targets and all(isinstance(t, str) for t in targets)):
        raise ConfigError(f"lora.target_modules must be a non-empty list of module names, got {targets!r}")
    if lc.get("param_dtype") not in ("float32", "bfloat16"):
        raise ConfigError(f"lora.param_dtype must be float32 or bfloat16, got {lc.get('param_dtype')!r}")
    if lc["r"] > cfg["engine"]["max_lora_rank"]:
        raise ConfigError(f"lora.r={lc['r']} > engine.max_lora_rank={cfg['engine']['max_lora_rank']}: "
                          "vLLM would refuse the adapter")
    for key in ("push_every", "push_resume_every"):
        if not (_is_int(hub.get(key)) and hub[key] >= 1):
            raise ConfigError(f"hub.{key} must be an integer >= 1, got {hub.get(key)!r}")
    late = sorted(s for s in tc["eval_steps"] if s > tc["steps"])
    if late:
        logger.warning("train.eval_steps %s come after train.steps=%d and will not run", late, tc["steps"])
    if tc["fork_step"] > tc["steps"]:
        logger.warning("train.fork_step=%d comes after train.steps=%d: no fork state", tc["fork_step"], tc["steps"])


def run_name(cfg: Mapping) -> str:
    """<arm>-s<seed>, or sqcap-s<seed> for a capped sq run (train.sq_weight_cap_nats), with -tthink before -s<seed>
    when the teacher thinks (train.teacher_thinking): each its own folder, Hub path and W&B name, so a capped or
    thinking-teacher run never writes where another kind of run lives."""
    tc = cfg["train"]
    name = "sqcap" if tc.get("sq_weight_cap_nats") is not None else tc["arm"]
    return f"{name}{'-tthink' if tc.get('teacher_thinking') else ''}-s{tc['seed']}"


def run_dir_for(cfg: Mapping) -> Path:
    return resolve_path(cfg.get("run_dir") or f"runs/phaseA/{run_name(cfg)}")


def _hash_without(cfg: Mapping, operational: Sequence[str]) -> str:
    trimmed = copy.deepcopy(dict(cfg))
    for dotted in (*operational, *HASHED_WHEN_SET):
        *parents, last = dotted.split(".")
        node = trimmed
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        # `is`: the defaults are None and False, and 0 must not pass for false
        if isinstance(node, dict) and (dotted in operational or node.get(last) is HASHED_WHEN_SET[dotted]):
            node.pop(last, None)
    payload = json.dumps({"config": trimmed, "prompt_version": prompts.PROMPT_VERSION}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def config_hash(cfg: Mapping) -> str:
    """Hash of every setting that shapes the training trajectory (all but OPERATIONAL_KEYS) + PROMPT_VERSION."""
    return _hash_without(cfg, OPERATIONAL_KEYS)


def config_hash_v1(cfg: Mapping) -> str:
    """config_hash as a5c1e99 computed it (OPERATIONAL_KEYS_V1), for resume states without hash_version. Keys added
    since then are left out as they would have been: OPERATIONAL_SINCE_V1, and HASHED_WHEN_SET at its default."""
    return _hash_without(cfg, (*OPERATIONAL_KEYS_V1, *OPERATIONAL_SINCE_V1))


_MISSING = object()


def _dotted(cfg: object, dotted: str) -> object:
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


def _rel(path: str | os.PathLike, base: str | os.PathLike | None = None) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(base or repo_root()).resolve()).as_posix()
    except ValueError:
        return str(path)


# ------------------------------------------------------------------------------------- pool and schedule


def read_rows(path: str | os.PathLike) -> list[dict]:
    """Rows of a JSONL file; a malformed line (a write cut off by a crash) is skipped with a warning."""
    path = Path(path)
    rows: list[dict] = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning("%s:%d: ignoring malformed line", path.name, lineno)
    return rows


def _rewrite_rows(path: Path, rows: Sequence[Mapping]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)


def keep_rows(path: str | os.PathLike, keep: Callable[[Mapping], bool]) -> None:
    path = Path(path)
    rows = read_rows(path)
    kept = [r for r in rows if keep(r)]
    if len(kept) != len(rows):
        _rewrite_rows(path, kept)


def heldout_ids(entries) -> list[str]:
    """IDs from a data/heldout.json list: math500/gsm8k_test hold id strings, critic_heldout holds
    {id, source, level, p_hat} records (promote_phase0.py)."""
    return [e["id"] if isinstance(e, Mapping) else e for e in entries or []]


def load_pool(cfg: Mapping) -> tuple[list[dict], dict]:
    """train.pool_file ({id, source, level, p_hat}) joined by id with the train pool, minus train.exclude_ids,
    sorted by id; the prompt order is built from it. The checks cover every id the file lists, excluded ones
    included, and an excluded id the file does not list is an error (a misspelt id would exclude nothing)."""
    tc = cfg["train"]
    pool_path, heldout_path = resolve_path(tc["pool_file"]), resolve_path(tc["heldout_file"])
    records = read_rows(pool_path)
    ids = [r["id"] for r in records]
    if not ids:
        raise ValueError(f"{pool_path} has no prompts")
    duplicated = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicated:
        raise ValueError(f"{pool_path} lists {len(duplicated)} ids more than once: {duplicated[:5]}")
    excluded = sorted(tc["exclude_ids"])
    unknown = sorted(set(excluded) - set(ids))
    if unknown:
        raise ValueError(f"train.exclude_ids lists ids that are not in {pool_path.name}: {unknown}")
    heldout = json.loads(heldout_path.read_text(encoding="utf-8"))
    if heldout.get("revisions") is not None and heldout["revisions"] != config_revisions(cfg):
        raise ValueError(f"{heldout_path} was made at revisions {heldout['revisions']}, but the config pins "
                         f"{config_revisions(cfg)}: its row-index ids would name other questions")
    held = {i for key in ("math500", "gsm8k_test", "critic_heldout") for i in heldout_ids(heldout.get(key))}
    leaked = sorted(set(ids) & held)
    if leaked:
        raise ValueError(f"{len(leaked)} held-out ids ({heldout_path.name}) are in {pool_path.name}: {leaked[:5]}")
    train_pool, train_stats = data.load_train_pool(cfg)
    by_id = {ex["id"]: ex for ex in train_pool}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} ids of {pool_path.name} are not in the train pool built from the pinned "
                         f"datasets: {missing[:5]}")
    dropped = set(excluded)
    pool = sorted(({**by_id[r["id"]], "p_hat": r.get("p_hat")} for r in records if r["id"] not in dropped),
                  key=lambda ex: ex["id"])
    fingerprints = pool_fingerprints(train_pool, records, excluded)
    checked = data.check_pool_fingerprints(fingerprints, data.committed_pool_fingerprints(),
                                           revisions=dataset_revisions(cfg))
    stats = {  # run_meta.json records these under phaseA.pool
        "n_prompts": len(pool),
        "n_in_pool_file": len(records),
        "excluded_ids": excluded,
        "by_source": dict(sorted(Counter(ex["source"] for ex in pool).items())),
        "fingerprint": data.pool_fingerprint(pool),
        "fingerprint_v2": fingerprints["phaseA_pool"]["fingerprint_v2"],  # with the reference solutions
        "pool_file": _rel(pool_path),
        "train_pool_fingerprint": train_stats.get("fingerprint"),
        "fingerprints_v2": fingerprints,  # the train pool, the pool file's prompts and this pool
        "fingerprints_v2_checked": checked,  # those matched against data/pool_fingerprint_v2.json
    }
    logger.info("Phase A pool: %d prompts %s, %d excluded by train.exclude_ids %s (fingerprint %s, v2 %s; checked "
                "against %s: %s)", len(pool), stats["by_source"], len(excluded), excluded, stats["fingerprint"],
                stats["fingerprint_v2"], data.POOL_FINGERPRINTS, checked or "nothing comparable")
    return pool, stats


def _records_key(records: Sequence[Mapping]) -> str:
    """What a pool file holds, independent of its line endings: sha256 of its records, in file order."""
    payload = json.dumps([dict(r) for r in records], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def pool_fingerprints(train_pool: Sequence[Mapping], records: Sequence[Mapping], excluded: Sequence[str]) -> dict:
    """data.pool_fingerprint (v1) and pool_fingerprint_v2 (with the solutions) of three pools, each with the key
    data.check_pool_fingerprints compares on: the train pool (load order), the pool file's prompts (sorted by id) and
    the Phase A pool, the pool file minus ``excluded`` (sorted by id)."""
    by_id = {ex["id"]: ex for ex in train_pool}
    missing = [r["id"] for r in records if r["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} pool-file ids are not in the train pool: {missing[:5]}")
    file_pool = sorted((by_id[r["id"]] for r in records), key=lambda ex: ex["id"])
    kept = [ex for ex in file_pool if ex["id"] not in set(excluded)]
    key = _records_key(records)
    return {"train_pool": data.fingerprint_entry(train_pool, data.ids_key(train_pool)),
            "filtered_pool": data.fingerprint_entry(file_pool, {"pool_file_records": key}),
            "phaseA_pool": data.fingerprint_entry(kept, {"pool_file_records": key, "excluded_ids": sorted(excluded)})}


class PromptSchedule:
    """Prompt ids per step: the sorted pool ids (load_pool's, so without train.exclude_ids) shuffled per epoch,
    P consecutive ids per step.

    Epoch 0 is shuffled with derive_seed(seed, "phaseA", "order"), epoch e > 0 with derive_seed(seed, "phaseA",
    "order", e); step s takes positions s*P .. s*P+P-1 of the concatenated epochs. The arm plays no part.
    """

    def __init__(self, pool_ids: Sequence[str], seed: int, prompts_per_step: int):
        self.ids = sorted(pool_ids)
        if len(self.ids) < prompts_per_step:
            raise ValueError(f"the pool has {len(self.ids)} prompts, fewer than prompts_per_step={prompts_per_step}")
        self.seed, self.P = seed, prompts_per_step
        self._orders: dict[int, list[str]] = {}

    def epoch_order(self, epoch: int) -> list[str]:
        if epoch not in self._orders:
            key = (derive_seed(self.seed, "phaseA", "order") if epoch == 0
                   else derive_seed(self.seed, "phaseA", "order", epoch))
            order = list(self.ids)
            random.Random(key).shuffle(order)
            self._orders[epoch] = order
        return self._orders[epoch]

    def step_ids(self, step: int) -> list[str]:
        out, pos, n = [], step * self.P, len(self.ids)
        while len(out) < self.P:
            epoch, offset = divmod(pos, n)
            take = min(self.P - len(out), n - offset)
            out.extend(self.epoch_order(epoch)[offset : offset + take])
            pos += take
        return out


def rollout_seed(seed: int, step: int, prompt_id: str) -> int:
    """vLLM seed of one prompt's G rollouts at step s (0-based); vLLM gives the samples seed, seed+1, ..."""
    return derive_seed(seed, "phaseA", "rollout", step, prompt_id)


# ----------------------------------------------------------------------------------- model and optimizer


def lora_config(cfg: Mapping):
    """peft.LoraConfig from cfg["lora"]: the policy's adapter, and the critic's adapter "v" (same settings)."""
    from peft import LoraConfig

    lc = cfg["lora"]
    return LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                      target_modules=list(lc["target_modules"]), bias="none", task_type="CAUSAL_LM")


def build_policy(cfg: Mapping, device: str):
    """Frozen base (scoring.load_model: cfg dtype, SDPA) wrapped with a seeded LoRA adapter whose B is 0.

    B = 0 makes the step-0 policy exactly the base model; A is drawn from derive_seed(train.seed, "phaseA",
    "lora_init"), so the same seed gives the same initial adapter in both arms.
    """
    from peft import get_peft_model

    lc, tc = cfg["lora"], cfg["train"]
    base = scoring.load_model(cfg, device)
    base.requires_grad_(False)
    torch.manual_seed(derive_seed(tc["seed"], "phaseA", "lora_init"))
    model = get_peft_model(base, lora_config(cfg))
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n, _ in trainable):
        raise RuntimeError(f"expected only LoRA parameters to be trainable, got {[n for n, _ in trainable][:5]}")
    dtype = getattr(torch, lc["param_dtype"])
    for _, p in trainable:
        p.data = p.data.to(dtype)
    if any(bool(p.detach().ne(0).any()) for n, p in trainable if "lora_B" in n):
        raise RuntimeError("a freshly initialised LoRA B matrix is not zero: step 0 would not be the base model")
    if tc["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.eval()
    logger.info("policy: %s + LoRA r=%d alpha=%s on %s (%.1fM trainable %s params)", cfg["model"]["name"], lc["r"],
                lc["alpha"], ",".join(lc["target_modules"]), sum(p.numel() for _, p in trainable) / 1e6,
                lc["param_dtype"])
    return model


def warmup_factor(epoch: int, warmup: int) -> float:
    """LR multiplier of update epoch+1: linear warmup 1/warmup, 2/warmup, ... up to 1, then constant."""
    return 1.0 if warmup <= 0 else min(1.0, (epoch + 1) / warmup)


def make_optimizer(cfg: Mapping, params: Sequence[torch.Tensor]):
    tc = cfg["train"]
    optimizer = torch.optim.AdamW(params, lr=tc["lr"], betas=tuple(tc["betas"]), eps=tc["eps"],
                                  weight_decay=tc["weight_decay"])
    warmup = tc["warmup_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: warmup_factor(epoch, warmup))
    return optimizer, scheduler


@contextlib.contextmanager
def adapters_disabled(model) -> Iterator[None]:
    """model.disable_adapter() (the base model inside the block), with every LoRA parameter's requires_grad put back
    after it: on exit PEFT re-enables the active adapter alone and freezes any other one (Phase B's critic "v")."""
    flags = [(p, p.requires_grad) for n, p in model.named_parameters() if "lora_" in n]
    try:
        with model.disable_adapter():
            yield
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)


def policy_logits(model, prompt_ids, completions, *, adapter: bool, grad: bool):
    """scoring.completion_logits with the adapter on or off. grad=True runs in train mode, where HF applies
    gradient checkpointing; dropout is 0 everywhere, so the mode changes nothing else."""
    model.train(grad)
    with contextlib.ExitStack() as stack:
        if not grad:
            stack.enter_context(torch.no_grad())  # not inference_mode: these logits meet autograd tensors
        if not adapter:
            stack.enter_context(adapters_disabled(model))
        return scoring.completion_logits(model, prompt_ids, completions)


def micro_batches(items: Sequence[Mapping], max_tokens: int) -> list[list[int]]:
    """Token-budget micro-batches; a sequence counts with the LONGER of its teacher and student prompts."""
    lengths = [(max(len(it["student_prompt_ids"]), len(it["teacher_prompt_ids"])), len(it["completion_token_ids"]))
               for it in items]
    return batching.token_budget_batches(lengths, max_tokens, max(1, len(items)))


def mean_kl(model, items: Sequence[Mapping], kind: str, *, micro_batch_tokens: int, chunk_size: int) -> float | None:
    """Token-mean KL over fixed sequences, no grad.

    probe_D:    KL(teacher || current student): adapter off + teacher prompt vs adapter on + student prompt.
    kl_to_base: KL(pi_theta || pi_0): adapter on vs off, both on the student prompt. per_token_fkl(s, t) is
                KL(t || s), so the adapter-off logits go in the student slot.
    Shared by the trainers' probes and scripts/probe_report.py.
    """
    total, count = 0.0, 0
    for idx in micro_batches(items, micro_batch_tokens):
        sub = [items[i] for i in idx]
        completions = [it["completion_token_ids"] for it in sub]
        s_prompts = [it["student_prompt_ids"] for it in sub]
        if kind == "probe_D":
            ref, mask = policy_logits(model, [it["teacher_prompt_ids"] for it in sub], completions, adapter=False,
                                      grad=False)
            cur, _ = policy_logits(model, s_prompts, completions, adapter=True, grad=False)
            D, _ = scoring.per_token_fkl(cur, ref, mask, chunk_size=chunk_size)
        elif kind == "kl_to_base":
            cur, mask = policy_logits(model, s_prompts, completions, adapter=True, grad=False)
            ref, _ = policy_logits(model, s_prompts, completions, adapter=False, grad=False)
            D, _ = scoring.per_token_fkl(ref, cur, mask, chunk_size=chunk_size)
        else:
            raise ValueError(f"unknown KL kind {kind!r}: probe_D or kl_to_base")
        total += float(D.sum())
        count += int(mask.sum())
        del cur, ref, D, mask
    return total / count if count else None


# -------------------------------------------------------------------------------------- step statistics


def grade_rollouts(grader, outs: Sequence[Sequence[Mapping]], examples: Sequence[Mapping]):
    """(rewards, statuses) per prompt per sample, from one grade_many call in the GradingPool."""
    texts = [s["text"] for samples in outs for s in samples]
    answers = [ex["answer"] for ex, samples in zip(examples, outs) for _ in samples]
    flat = grader.grade_many(texts, answers, detail=True)
    rewards, statuses, i = [], [], 0
    for samples in outs:
        chunk = flat[i : i + len(samples)]
        rewards.append([int(score) for score, _ in chunk])
        statuses.append([status for _, status in chunk])
        i += len(samples)
    return rewards, statuses


def _concat(items: Sequence[Mapping], key: str, dtype=np.float64) -> np.ndarray:
    parts = [np.asarray(it[key], dtype=dtype) for it in items]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)


def summarize_step(items: Sequence[Mapping], arm: str, tau: float | None = None) -> dict:
    """Step metrics from per-rollout D, r, logp_s, sampler_logprobs, answer masks, rewards and finish reasons.
    ``tau``: the sq weight cap (train.sq_weight_cap_nats), None uncapped."""
    D, r = _concat(items, "D"), _concat(items, "r")
    gap = _concat(items, "sampler_logprobs") - _concat(items, "logp_s")
    answer = _concat(items, "answer", dtype=bool)
    n, total = int(D.size), float(D.sum())
    finished = [it for it in items if not it["truncated"]]

    def share(x: float):
        return x / total if total > 0 else None

    if tau is None:
        loss = losses.loss_value(arm, n, total, float((D * D).sum()))
    else:
        c = np.minimum(D, tau)
        loss = losses.loss_value(arm, n, total, float((c * D).sum()), float(c.sum()))
    out = {"loss": loss, "token_mean_D": total / n if n else None}
    if n:
        p50, p90, p99 = (float(v) for v in np.percentile(D, [50, 90, 99]))
        top_k = max(1, math.ceil(0.01 * n))
        out.update(D_p50=p50, D_p90=p90, D_p99=p99, D_max=float(D.max()),
                   top1pct_share_of_D=share(float(np.partition(D, n - top_k)[n - top_k :].sum())),
                   answer_share_of_D=share(float(D[answer].sum())), mean_r=float(r.mean()),
                   sampler_gap=float(np.abs(gap).mean()), sampler_gap_signed=float(gap.mean()))
    else:
        out.update(dict.fromkeys(("D_p50", "D_p90", "D_p99", "D_max", "top1pct_share_of_D", "answer_share_of_D",
                                  "mean_r", "sampler_gap", "sampler_gap_signed")))
    weights = losses.sq_weight_stats(D, tau)  # w = c / mean c, c = min(D, tau): the sq weights, logged for both arms
    out.update(
        sq_w_max=weights["sq_w_max"],
        sq_eff_token_frac=weights["sq_eff_token_frac"],
        sq_capped_frac=weights["sq_capped_frac"],
        reward_mean=float(np.mean([it["reward"] for it in items])) if items else None,
        truncation_rate=float(np.mean([it["truncated"] for it in items])) if items else None,
        finished_accuracy=float(np.mean([it["reward"] for it in finished])) if finished else None,
        mean_completion_len=float(np.mean([len(it["completion_token_ids"]) for it in items])) if items else None,
        n_tokens=n,
        n_sequences=len(items),
    )
    return out


def thinking_stats(items: Sequence[Mapping]) -> dict:
    """Logged when the teacher thinks (train.teacher_thinking). Its prompt ends at the bare assistant header, where a
    thinking-mode model opens <think>, while the student's first token comes after an empty think block. D_t0_mean is
    the mean D at completion position 0 (that mismatch) and D_rest_mean the token-mean D over the other positions;
    think_tag_rate is the share of rollouts whose decoded text contains <think> (the student opening a think block)."""
    first = [float(it["D"][0]) for it in items if len(it["D"])]
    rest = [np.asarray(it["D"][1:], dtype=np.float64) for it in items]
    rest_n = sum(len(r) for r in rest)
    return {"D_t0_mean": float(np.mean(first)) if first else None,
            "D_rest_mean": float(sum(r.sum() for r in rest) / rest_n) if rest_n else None,
            "think_tag_rate": float(np.mean([prompts.THINK_OPEN in it["text"] for it in items])) if items else None}


def sampler_gap(items: Sequence[Mapping]) -> float | None:
    """Mean |vLLM log-prob - trainer log-prob| over every sampled token of the step (the trainer's logp_s, from the
    student forward that the update backpropagates through): known before the update. summarize_step logs it too."""
    gap = _concat(items, "sampler_logprobs") - _concat(items, "logp_s")
    return float(np.abs(gap).mean()) if gap.size else None


GROUPS = ("gsm8k", "math_L3", "math_L4", "math_L5")  # by_group: the pool's sources, MATH by level


def group_of(item: Mapping) -> str | None:
    """A rollout's by_group group: gsm8k, or math_L<level> for MATH levels 3-5; None for anything else."""
    if item.get("source") == "gsm8k":
        return "gsm8k"
    if item.get("source") == "math" and item.get("level") in (3, 4, 5):
        return f"math_L{item['level']}"
    return None


def group_metrics(items: Sequence[Mapping]) -> dict:
    """The metrics row's by_group: per group of GROUPS, n_rollouts, reward_mean, reward_minus_p0 (the mean of each
    rollout's reward minus its prompt's Phase 0 p_hat from the pool file, which takes the prompts' difficulty out),
    truncation_rate, mean_completion_len and token_mean_D (over the rollouts that carry D). None where empty."""
    out = {}
    for group in GROUPS:
        sub = [it for it in items if group_of(it) == group]
        with_p0 = [it for it in sub if it.get("p_hat") is not None]
        with_D = [np.asarray(it["D"], dtype=np.float64) for it in sub if it.get("D") is not None]
        n_tokens = sum(d.size for d in with_D)
        out[group] = {
            "n_rollouts": len(sub),
            "reward_mean": float(np.mean([it["reward"] for it in sub])) if sub else None,
            "reward_minus_p0": float(np.mean([it["reward"] - it["p_hat"] for it in with_p0])) if with_p0 else None,
            "truncation_rate": float(np.mean([it["truncated"] for it in sub])) if sub else None,
            "mean_completion_len": float(np.mean([len(it["completion_token_ids"]) for it in sub])) if sub else None,
            "token_mean_D": float(sum(d.sum() for d in with_D) / n_tokens) if n_tokens else None,
        }
    return out


def truncation_counts(items: Sequence[Mapping], max_new_tokens: int) -> dict:
    """n_truncated_output: completions that reached max_new_tokens; n_truncated_context: finish_reason "length" with
    a shorter completion (the context limit cut it: rollout.check_prompts_fit rules that out before generation);
    n_empty: completions without a token."""
    lengths = [len(it["completion_token_ids"]) for it in items]
    return {"n_truncated_output": sum(n >= max_new_tokens for n in lengths),
            "n_truncated_context": sum(it["finish_reason"] == "length" and n < max_new_tokens
                                       for it, n in zip(items, lengths)),
            "n_empty": sum(n == 0 for n in lengths)}


def top_tokens(items: Sequence[Mapping], tokenizer, k: int, context: int, tau: float | None = None) -> list[dict]:
    """The k tokens with the largest D in the step, each with its sq weight w = c / mean c (c = min(D, tau), D
    uncapped) and decoded context."""
    lengths = [len(it["D"]) for it in items]
    D = _concat(items, "D")
    if D.size == 0 or k <= 0:
        return []
    c = D if tau is None else np.minimum(D, tau)
    mean_c = float(c.mean())
    k = min(k, D.size)
    top = np.argpartition(-D, k - 1)[:k]
    top = top[np.argsort(-D[top], kind="stable")]
    starts = np.cumsum([0, *lengths[:-1]])
    out = []
    for flat in top:
        i = int(np.searchsorted(starts, flat, side="right") - 1)
        t = int(flat - starts[i])
        ids = list(items[i]["completion_token_ids"])
        token = tokenizer.decode([ids[t]])
        left, right = tokenizer.decode(ids[max(0, t - context) : t]), tokenizer.decode(ids[t + 1 : t + 1 + context])
        out.append({"prompt_id": items[i]["prompt_id"], "sample_idx": items[i]["sample_idx"], "t": t,
                    "token_id": int(ids[t]), "token": token, "D": float(D[flat]),
                    "w": float(c[flat]) / mean_c if mean_c > 0 else None, "context": f"{left}[[{token}]]{right}"})
    return out


def probe_rise(history: Mapping[int, float], s: int, fraction: float | None) -> dict | None:
    """train.stop_on_probe_rise: the probe of the policy after s updates (metrics row step s + 1) stops the run if
    that step is >= PROBE_RISE_MIN_STEP and its probe_D exceeds the running minimum over all earlier probes by
    more than ``fraction``. ``history``: policy step -> probe_D. None when it does not stop (or the guard is off)."""
    if fraction is None or s + 1 < PROBE_RISE_MIN_STEP or history.get(s) is None:
        return None
    earlier = [v for k, v in history.items() if k < s and v is not None and math.isfinite(v)]
    if not earlier:
        return None
    low, now = min(earlier), float(history[s])
    if not now > low * (1.0 + fraction):
        return None
    return {"reason": "probe_rise", "step": s + 1, "probe_D": now, "running_min": low, "rise": now / low - 1.0,
            "stop_on_probe_rise": fraction}


def gpu_memory() -> dict:
    """peak_gpu_mem_gb: this process's PyTorch peak since the step began (training; vLLM's engine core runs in its
    own process). gpu_mem_used_gb: the whole device at the end of the step (vLLM included)."""
    if not torch.cuda.is_available():
        return {"peak_gpu_mem_gb": None, "gpu_mem_used_gb": None}
    free, total = torch.cuda.mem_get_info()
    return {"peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "gpu_mem_used_gb": round((total - free) / 2**30, 2)}


@contextlib.contextmanager
def _timer(acc: Counter, key: str, sync: bool = False) -> Iterator[None]:
    if sync:
        torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        yield
    finally:
        if sync:
            torch.cuda.synchronize()
        acc[key] += time.perf_counter() - start


# --------------------------------------------------------------------------------------- files and Hub


def needs_adapter(step: int, tc: Mapping) -> bool:
    """adapters/step_XXXX/ is written every checkpoint_every steps, at eval steps, at fork_step and at the end."""
    return (step % tc["checkpoint_every"] == 0 or step in tc["eval_steps"] or step == tc["fork_step"]
            or step == tc["steps"])


def push_plan(step: int, cfg: Mapping) -> tuple[bool, bool]:
    """(push now, include resume/): every hub.push_every steps; resume/ (~0.9 GB of optimizer state) only every
    hub.push_resume_every steps, at fork_step and at the end, which are pushed in any case."""
    hub, tc = cfg["hub"], cfg["train"]
    with_resume = step % hub["push_resume_every"] == 0 or step in (tc["fork_step"], tc["steps"])
    return step % hub["push_every"] == 0 or with_resume, with_resume


def step_name(step: int) -> str:
    return f"step_{step:04d}"


def fork_name(step: int) -> str:
    return f"fork_step{step:04d}"


def _write_parquet(rows: Sequence[Mapping], schema, path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(list(rows), schema=schema), tmp)
    os.replace(tmp, path)


def rollout_schema():
    import pyarrow as pa

    ints, floats = pa.list_(pa.int32()), pa.list_(pa.float32())
    return pa.schema([
        ("arm", pa.string()), ("seed", pa.int32()),
        ("step", pa.int32()),  # policy that sampled the rollout: updates applied before it (0 = base model)
        ("prompt_id", pa.string()), ("sample_idx", pa.int32()), ("source", pa.string()), ("level", pa.int32()),
        ("rollout_seed", pa.int64()),  # the prompt's vLLM seed; sample i used rollout_seed + i
        ("student_prompt_ids", ints), ("completion_token_ids", ints), ("completion_len", pa.int32()),
        ("finish_reason", pa.string()), ("truncated", pa.bool_()), ("reward", pa.int8()),
        ("grade_status", pa.string()),  # "ok" | "timeout" | "crash" (the latter two scored 0)
        ("text", pa.string()), ("temperature", pa.float32()),
        ("sampler_logprobs", floats),  # vLLM's log-prob of each sampled token
        ("student_logprob_sampled", floats), ("teacher_logprob_sampled", floats),  # the trainer's, same tokens
        ("D", floats),  # KL(teacher || student) per position
        ("adapter_id", pa.string()),  # sha256 of the adapter weights vLLM sampled with
    ])


def probe_schema():
    import pyarrow as pa

    ints = pa.list_(pa.int32())
    return pa.schema([("prompt_id", pa.string()), ("sample_idx", pa.int32()), ("student_prompt_ids", ints),
                      ("teacher_prompt_ids", ints), ("completion_token_ids", ints)])


def probe_file_schema():
    """The shared probe file (scripts/build_probe.py): probe_schema() (teacher prompt with thinking off), plus the
    prompt's source and level and the teacher prompt rendered with thinking on (train.teacher_thinking runs)."""
    import pyarrow as pa

    return pa.schema([*probe_schema(), ("source", pa.string()), ("level", pa.int32()),
                      ("teacher_prompt_ids_thinking", pa.list_(pa.int32()))])


class ProbeFileError(ValueError):
    """train.probe_file is missing, altered, or made for another model revision or prompt set."""


def probe_manifest_path(path: str | os.PathLike) -> Path:
    return Path(path).with_suffix(".json")


def load_probe_file(cfg: Mapping) -> tuple[list[dict] | None, dict | None]:
    """train.probe_file, the shared probe set (scripts/build_probe.py): (rows, what run_meta records), or (None,
    None) when the key is null. Refuses a missing file or manifest, a file whose sha256 is not the manifest's, and a
    manifest that names another model revision or prompt fingerprint than this run's."""
    import pyarrow.parquet as pq

    rel = cfg["train"].get("probe_file")
    if rel is None:
        return None, None
    path = resolve_path(rel)
    manifest_path = probe_manifest_path(path)
    if not path.is_file() or not manifest_path.is_file():
        raise ProbeFileError(f"train.probe_file={rel}: {path.name} or its manifest {manifest_path.name} is missing. "
                             "Build both with `python scripts/build_probe.py --hf_repo USER/REPO` and commit them, or "
                             "run with train.probe_file=null (no probe64_D).")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha = runmeta.file_sha256(path)
    problems = []
    if manifest.get("sha256") != sha:
        problems.append(f"the file's sha256 is {sha}, its manifest says {manifest.get('sha256')}")
    if manifest.get("model_revision") != cfg["model"]["revision"]:
        problems.append(f"made for model revision {manifest.get('model_revision')}, this run uses "
                        f"{cfg['model']['revision']}")
    if manifest.get("prompt_fingerprint") != prompts.prompt_fingerprint():
        problems.append(f"made with prompt fingerprint {manifest.get('prompt_fingerprint')}, this code has "
                        f"{prompts.prompt_fingerprint()} (PROMPT_VERSION {prompts.PROMPT_VERSION})")
    if problems:
        raise ProbeFileError(f"refusing train.probe_file={rel}: {'; '.join(problems)}. Rebuild it with "
                             "scripts/build_probe.py, or run with train.probe_file=null.")
    rows = pq.read_table(path).to_pylist()
    info = {"file": _rel(path), "sha256": sha, "n_rollouts": len(rows),
            "n_prompts": len({r["prompt_id"] for r in rows}),
            **{key: manifest.get(key) for key in ("seed", "sample_idx", "model_revision", "prompt_fingerprint")}}
    return rows, info


def probe_items(rows: Sequence[Mapping], teacher_thinking: bool) -> list[dict]:
    """The probe file's rows as mean_kl items, with the teacher prompt the run's teacher sees."""
    key = "teacher_prompt_ids_thinking" if teacher_thinking else "teacher_prompt_ids"
    return [{"prompt_id": r["prompt_id"], "sample_idx": r["sample_idx"], "student_prompt_ids": r["student_prompt_ids"],
             "teacher_prompt_ids": r[key], "completion_token_ids": r["completion_token_ids"]} for r in rows]


def reset_after(run_dir: Path, step: int) -> None:
    """Remove the outputs of every step a (re)start redoes, i.e. after ``step`` (0 = a fresh start): their rows in
    metrics/top_tokens/evals (a fresh start also drops the step-0 eval row, which is rewritten), the rollouts of
    policies >= ``step``, and adapters, eval outputs and fork states of later steps."""
    keep_rows(run_dir / METRICS, lambda r: r.get("step", 0) <= step)
    keep_rows(run_dir / TOP_TOKENS, lambda r: r.get("step", 0) <= step)
    keep_rows(run_dir / EVALS, lambda r: step > 0 and r.get("step", 0) <= step)

    def index(path: Path) -> int | None:
        match = _INDEXED_RE.fullmatch(path.name)
        return int(match.group(1)) if match else None

    for path in (run_dir / ROLLOUTS_DIR).glob("step_*"):
        if (i := index(path)) is not None and i >= step:
            path.unlink()
    for path in [*(run_dir / ADAPTERS_DIR).glob("step_*"), *(run_dir / EVAL_DIR).glob("step_*"),
                 *run_dir.glob("fork_step*")]:
        if (i := index(path)) is not None and i > step:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    if step == 0:
        (run_dir / PROBE_SET).unlink(missing_ok=True)


def check_run_dir(run_dir: Path, arm: str, seed: int, tau: float | None = None, teacher_thinking: bool = False) -> None:
    """Refuse a run directory that already belongs to another arm or seed, or to a capped run when this one is
    uncapped (train.sq_weight_cap_nats; a run_meta without the key is uncapped), or the reverse, or to a run whose
    teacher thinks when this one's does not (train.teacher_thinking; a run_meta without the key: it does not), or the
    reverse."""
    stage = (runmeta.read_run_meta(run_dir).get("stages") or {}).get(STAGE)
    if not stage:
        return
    prev = (stage.get("config") or {}).get("train") or {}
    if (prev.get("arm"), prev.get("seed")) != (arm, seed):
        raise ResumeError(f"{run_dir} holds the run train.arm={prev.get('arm')} train.seed={prev.get('seed')}; "
                          f"refusing to write train.arm={arm} train.seed={seed} into it. Use another run_dir.")
    if prev.get("sq_weight_cap_nats") != tau:
        raise ResumeError(f"{run_dir} holds a run with train.sq_weight_cap_nats={prev.get('sq_weight_cap_nats')}; "
                          f"refusing to write a run with train.sq_weight_cap_nats={tau} into it (capped and "
                          "uncapped runs never share a folder). Use another run_dir.")
    then = bool(prev.get("teacher_thinking", False))
    if then != teacher_thinking:
        raise ResumeError(f"{run_dir} holds a run with train.teacher_thinking={then}; refusing to write a run with "
                          f"train.teacher_thinking={teacher_thinking} into it (their teachers score differently). Use "
                          "another run_dir.")


def _v1_state_diffs(run_dir: Path, cfg: Mapping, meta: Mapping) -> list[str]:
    """Why a resume state without hash_version (a5c1e99 or earlier) cannot continue this run: its hash, with the
    old formula, must match, and the settings that formula left out (HASHED_SINCE_V2) must equal the ones in the
    run's run_meta.json, the config the run last started with."""
    diffs = []
    old = config_hash_v1(cfg)
    if meta.get("config_hash") != old:
        diffs.append(f"config_hash (a5c1e99 formula; the state has no hash_version): saved "
                     f"{meta.get('config_hash')!r}, now {old!r}")
    recorded = ((runmeta.read_run_meta(run_dir).get("stages") or {}).get(STAGE) or {}).get("config")
    for dotted in HASHED_SINCE_V2:
        then, now = _dotted(recorded, dotted), _dotted(cfg, dotted)
        if then is _MISSING or then != now:
            shown = f"not recorded in {runmeta.RUN_META}" if then is _MISSING else f"{then!r} in {runmeta.RUN_META}"
            diffs.append(f"{dotted}: {shown}, now {'missing' if now is _MISSING else repr(now)}")
    return diffs


def resume_point(run_dir: Path, cfg: Mapping, *, arm: str, seed: int, chash: str, pool_fingerprint: str,
                 git: Mapping | None = None) -> dict | None:
    """The resume state's meta, or None if there is none. Raises ResumeError if it cannot continue this run.

    The state's config_hash must equal ``chash`` (its hash_version, HASH_VERSION). A state without hash_version was
    written by a5c1e99 or earlier: see _v1_state_diffs. A state that records its checkout (git_commit, git_dirty)
    continues only if it was written from a clean tree and ``git`` (this checkout) is clean too; a different commit
    is only logged, with the files it changes under src/critic_handoff/. States without those fields (2666a3e or
    earlier) resume as before."""
    meta = checkpoint.read_state_meta(run_dir / RESUME_DIR)
    if meta is None:
        return None
    expected = {"arm": arm, "seed": seed, "pool_fingerprint": pool_fingerprint,
                "sq_weight_cap_nats": cfg["train"].get("sq_weight_cap_nats"),  # a state without it is uncapped
                "teacher_thinking": bool(cfg["train"].get("teacher_thinking", False))}
    saved = {"teacher_thinking": False, **meta}  # a state without it was written with the teacher's thinking off
    diffs = [f"{key}: saved {saved.get(key)!r}, now {value!r}" for key, value in expected.items()
             if saved.get(key) != value]
    version = meta.get("hash_version")
    if version is None:
        diffs += _v1_state_diffs(run_dir, cfg, meta)
    elif version != HASH_VERSION or meta.get("config_hash") != chash:
        diffs.append(f"config_hash: saved {meta.get('config_hash')!r} (hash_version {version}), now {chash!r} "
                     f"(hash_version {HASH_VERSION})")
    if diffs:
        raise ResumeError(f"refusing to resume from {run_dir / RESUME_DIR}: {'; '.join(diffs)}. A resume continues "
                          "the same run (arm, seed, pool and every setting outside train_opsd.OPERATIONAL_KEYS). "
                          "Use a new run_dir, or delete resume/ to start over.")
    check_state_checkout(meta, git, run_dir / RESUME_DIR)
    if version is None:
        logger.warning("%s has no hash_version (written by a5c1e99 or earlier): accepted, since its config hash "
                       "(old formula) matches and %s equal the run's run_meta.json; new states record hash_version "
                       "%d", run_dir / RESUME_DIR, ", ".join(HASHED_SINCE_V2), HASH_VERSION)
    return meta


def check_state_checkout(meta: Mapping, git: Mapping | None, path: Path) -> None:
    """A resume state that records its checkout (git_commit, git_dirty) continues only if it was written from a clean
    tree and this checkout (``git``) is clean too; another commit is only logged, with the files it changes under
    src/critic_handoff/. A state without those fields is not checked. Phase B's resume states use it too."""
    if "git_dirty" not in meta:
        return
    git = git or {}
    if meta["git_dirty"]:
        raise ResumeError(f"refusing to resume from {path}: it was written by a run started with uncommitted changes, "
                          f"so no commit records its code. Delete {path.name}/ to start over.")
    if git.get("dirty"):
        raise ResumeError(f"refusing to resume from {path}: the git tree has uncommitted changes. A resume continues "
                          "only from a clean tree: commit or stash them.")
    then, now = meta.get("git_commit"), git.get("commit")
    if then and now and then != now:
        changed = runmeta.git_changed_files(then, ["src/critic_handoff"])
        logger.warning("resuming %s, written at commit %s, at commit %s; changed under src/critic_handoff/: %s",
                       path, then[:12], now[:12],
                       "unknown (git cannot compare the commits)" if changed is None else changed or "nothing")


def start_history(run_dir: Path, stage: str = STAGE) -> list[dict]:
    """The earlier (re)starts of this run, from its run_meta.json: the resume_history list, or for a run_meta written
    before that list existed, the one start it describes. Each is {start_step, commit, dirty, started_at, env}."""
    prev = (runmeta.read_run_meta(run_dir).get("stages") or {}).get(stage)
    if not isinstance(prev, Mapping):
        return []
    if "resume_history" in prev:
        return list(prev["resume_history"] or [])
    git = prev.get("git") or {}
    return [{"start_step": (prev.get(stage) or {}).get("start_step"), "commit": git.get("commit"),
             "dirty": git.get("dirty"), "started_at": prev.get("started_at")}]


def step0_eval_row(cfg: Mapping) -> tuple[dict | None, list[str]]:
    """evals.jsonl's step-0 row from train.step0_eval (Phase 0's base-model eval), if its settings match this run.

    It stands in for an eval of the step-0 policy only when it used the same model and revision, sampling (cap,
    temperature, top_p, seed), samples per prompt, eval limit and dataset pins. Returns (row, []) or
    (None, the mismatches).
    """
    tc = cfg["train"]
    path = resolve_path(tc["step0_eval"])
    summary = runmeta.read_json(path)
    if not isinstance(summary, Mapping):
        return None, [f"{path} not found"]
    expected = {
        "step": 0, "adapter": None, "model": cfg["model"]["name"], "model_revision": cfg["model"]["revision"],
        "sampling": dict(cfg["sampling"]), "samples_per_prompt": cfg["eval"]["samples_per_prompt"],
        "limit": tc["eval_limit"],
    }
    problems = [f"{key}={summary.get(key)!r} (this run: {value!r})" for key, value in expected.items()
                if summary.get(key) != value]
    pins = dataset_revisions(cfg)
    for dataset, revision in (summary.get("dataset_revisions") or {}).items():
        if pins.get(dataset) != revision:
            problems.append(f"{dataset} at {revision} (pinned: {pins.get(dataset)})")
    if problems:
        return None, problems
    return {"step": 0, "source": _rel(path), "adapter": None, "limit": summary.get("limit"),
            "wall_seconds": summary.get("wall_seconds"), "dataset_revisions": summary.get("dataset_revisions"),
            "grading_timeouts": summary.get("grading_timeouts"), "evals": summary.get("evals")}, []


class Hub:
    """--hf_repo: push run_dir to <repo>:<path_in_repo> through scripts/hub_sync.py, like phase0.py."""

    def __init__(self, repo: str | None, run_dir: Path, path_in_repo: str):
        self.repo, self.run_dir, self.path_in_repo = repo, run_dir, path_in_repo

    def _call(self, action: str, *extra: str) -> int:
        cmd = [sys.executable, str(repo_root() / "scripts" / "hub_sync.py"), action, "--repo", self.repo, *extra]
        return subprocess.call(cmd)

    def check(self) -> None:
        if self.repo and self._call("check") != 0:
            raise SystemExit(f"--hf_repo {self.repo}: check failed (see above). Fix auth, or drop --hf_repo.")

    def push(self, message: str, include_resume: bool) -> float:
        """Upload run_dir (resume/ only if include_resume); returns the seconds it took."""
        if not self.repo:
            return 0.0
        args = ["--path", str(self.run_dir), "--path_in_repo", self.path_in_repo, "--message", message]
        for pattern in (*HUB_EXCLUDE, *(() if include_resume else (f"{RESUME_DIR}/**",))):
            args += ["--exclude", pattern]
        start = time.perf_counter()
        if self._call("push", *args) != 0:
            logger.warning("hub push failed; results are still on local disk in %s", self.run_dir)
        return time.perf_counter() - start

    def push_meta(self, message: str) -> float:
        """Upload run_meta.json and timing.json only: the final status after the run's last full push."""
        if not self.repo:
            return 0.0
        args = ["--path", str(self.run_dir), "--path_in_repo", self.path_in_repo, "--message", message,
                "--include", runmeta.RUN_META, "--include", runmeta.TIMING]
        start = time.perf_counter()
        if self._call("push", *args) != 0:
            logger.warning("hub push of %s failed; it is still on local disk in %s", runmeta.RUN_META, self.run_dir)
        return time.perf_counter() - start


# ---------------------------------------------------------------------------------------------- trainer


class Trainer:
    """One Phase A run: holds the engine, the policy, the optimizer and the run directory's outputs."""

    def __init__(self, cfg: Mapping, run_dir: Path, *, llm, tokenizer, grader, model, pool: Sequence[Mapping],
                 pool_stats: Mapping, chash: str, hub: Hub, wandb_run=None, git: Mapping | None = None,
                 probe_rows: Sequence[Mapping] | None = None):
        self.cfg, self.run_dir, self.tc = cfg, run_dir, cfg["train"]
        self.arm, self.seed = self.tc["arm"], self.tc["seed"]
        self.llm, self.tok, self.grader, self.model = llm, tokenizer, grader, model
        self.hub, self.wandb = hub, wandb_run
        self.pool_stats, self.chash = pool_stats, chash
        self.git = dict(git or {})  # the checkout this process started from: the code it runs
        self.tau = self.tc.get("sq_weight_cap_nats")  # the sq weight cap; None uncapped
        self.stop_rise = self.tc.get("stop_on_probe_rise")  # the early-stop guard; None off
        self.teacher_thinking = bool(self.tc.get("teacher_thinking", False))  # the teacher's prompt: thinking on
        self.save_adapters: list[str] | None = None  # adapters saved for vLLM (None: every one; Phase B: the policy)
        self.gap_stop = self.tc.get("sampler_gap_stop")  # the sampler-gap stop; None off
        # train.probe_file's rows as probe items (probe64_D), with the teacher prompt this run's teacher sees
        self.probe64 = probe_items(probe_rows, self.teacher_thinking) if probe_rows is not None else None
        self.by_id = {ex["id"]: ex for ex in pool}
        self.schedule = PromptSchedule(list(self.by_id), self.seed, self.tc["prompts_per_step"])
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer, self.scheduler = make_optimizer(cfg, self.params)
        self.cuda = next(model.parameters()).is_cuda
        self.encoded: dict[str, tuple[list[int], list[int]]] = {}
        self.prompts_checked = False
        self.probe_set: list[dict] | None = None
        self.probe_history: dict[int, float] = {}
        self.lr_alarm_done = False
        self.totals: Counter = Counter()

    # -- resume

    def save_state(self, path: Path, step: int) -> None:
        checkpoint.save_state(path, model=self.model, optimizer=self.optimizer, scheduler=self.scheduler, meta={
            "step": step, "arm": self.arm, "seed": self.seed, "config_hash": self.chash,
            "hash_version": HASH_VERSION, "pool_fingerprint": self.pool_stats["fingerprint"],
            "prompt_version": prompts.PROMPT_VERSION, "git_commit": self.git.get("commit"),
            "git_dirty": self.git.get("dirty"), "sq_weight_cap_nats": self.tau,
            "teacher_thinking": self.teacher_thinking, "saved_at": runmeta.now_iso(),
        })

    def restore(self, path: Path) -> dict:
        import pyarrow.parquet as pq

        meta = checkpoint.load_state(path, model=self.model, optimizer=self.optimizer, scheduler=self.scheduler)
        probe_path = self.run_dir / PROBE_SET
        if probe_path.exists():
            self.probe_set = pq.read_table(probe_path).to_pylist()
        else:
            logger.warning("%s is missing: probe_D cannot be measured in this run", probe_path)
        for row in read_rows(self.run_dir / METRICS):
            if row.get("probe_D") is not None:
                self.probe_history[int(row["rollout_step"])] = float(row["probe_D"])
        self.lr_alarm_done = any(s >= self.tc["probe_flat_step"] for s in self.probe_history if s > 0)
        logger.info("resumed from %s at step %d (saved %s)", path, meta["step"], meta.get("saved_at"))
        return meta

    # -- pieces of a step

    def encode(self, examples: Sequence[Mapping]) -> tuple[list[list[int]], list[list[int]]]:
        s_ids, t_ids = [], []
        for ex in examples:
            if ex["id"] not in self.encoded:
                self.encoded[ex["id"]] = (
                    prompts.encode(prompts.student_messages(ex["question"]), self.tok),
                    prompts.encode(prompts.teacher_messages(ex["question"], ex["solution"]), self.tok,
                                   thinking=self.teacher_thinking),
                )
            s, t = self.encoded[ex["id"]]
            s_ids.append(s)
            t_ids.append(t)
        if not self.prompts_checked:
            prompts.check_thinking_off(self.tok.decode(s_ids[0]))
            check_teacher = prompts.check_thinking_on if self.teacher_thinking else prompts.check_thinking_off
            check_teacher(self.tok.decode(t_ids[0]))
            self.prompts_checked = True
        rollout.check_prompts_fit(s_ids, [ex["id"] for ex in examples], self.cfg["sampling"]["max_new_tokens"],
                                  self.cfg["engine"]["max_model_len"])
        return s_ids, t_ids

    def check_adapter_identity(self, s_prompts, completions) -> None:
        """Step 0: with B = 0 the adapter must change nothing; a broken LoRA setup stops the run here."""
        on, mask = policy_logits(self.model, s_prompts, completions, adapter=True, grad=False)
        off, _ = policy_logits(self.model, s_prompts, completions, adapter=False, grad=False)
        diff = (on.float() - off.float()).abs()[mask.bool()]
        worst = float(diff.max()) if diff.numel() else 0.0
        if not (math.isfinite(worst) and worst <= ADAPTER_IDENTITY_ATOL):
            raise RuntimeError(f"step 0: student logits with the fresh adapter (B = 0) differ from the adapter-off "
                               f"logits by {worst:.3g} (> {ADAPTER_IDENTITY_ATOL}); the LoRA setup is broken")
        logger.info("step 0: adapter-on logits equal adapter-off logits (max |diff| %.3g)", worst)

    def mean_kl(self, items: Sequence[Mapping], kind: str) -> float | None:
        """mean_kl (probe_D or kl_to_base) on this run's model, micro-batch budget and chunk size."""
        return mean_kl(self.model, items, kind, micro_batch_tokens=self.tc["micro_batch_tokens"],
                       chunk_size=self.tc["chunk_size"])

    def no_probe(self) -> dict:
        """The probe fields of a metrics row without a probe."""
        return {"probe_D": None, "kl_to_base": None, **({"probe64_D": None} if self.probe64 is not None else {})}

    def probes(self, items: Sequence[Mapping], s: int) -> dict:
        out = {"probe_D": self.mean_kl(self.probe_set, "probe_D") if self.probe_set else None,
               "kl_to_base": self.mean_kl(items[: self.tc["probe_rollouts"]], "kl_to_base")}
        if self.probe64 is not None:  # the shared probe: measurement only (the early stop reads probe_D)
            out["probe64_D"] = self.mean_kl(self.probe64, "probe_D")
        logger.info("probes, policy step %d: probe_D %s, kl_to_base %s%s", s, out["probe_D"], out["kl_to_base"],
                    f", probe64_D {out['probe64_D']}" if "probe64_D" in out else "")
        if out["probe_D"] is not None:
            self.probe_history[s] = out["probe_D"]
            self.lr_alarm(s)
        return out

    def lr_alarm(self, s: int) -> None:
        """probe_D should fall as the student learns; flat by train.probe_flat_step means the LR is too low."""
        tc, start = self.tc, self.probe_history.get(0)
        if self.lr_alarm_done or s == 0 or s < tc["probe_flat_step"] or not start:
            return
        self.lr_alarm_done = True
        drop = 1.0 - self.probe_history[s] / start
        if drop < tc["probe_flat_drop"]:
            logger.warning("probe_D is flat: %.4f at step 0, %.4f at step %d (%.1f%% lower; expected at least %.0f%%). "
                           "The learning rate is probably too low for LoRA (README, Phase A).", start,
                           self.probe_history[s], s, 100 * drop, 100 * tc["probe_flat_drop"])
        else:
            logger.info("probe_D fell %.1f%% from step 0 to step %d (%.4f -> %.4f)", 100 * drop, s, start,
                        self.probe_history[s])

    def evaluate(self, step: int) -> dict:
        adapter = self.run_dir / ADAPTERS_DIR / step_name(step)
        out = evaluation.eval_checkpoint(self.cfg, adapter_path=adapter, llm=self.llm, grader=self.grader,
                                         output_dir=self.run_dir / EVAL_DIR / step_name(step),
                                         limit=self.tc["eval_limit"])
        results = out.get("results_path")
        row = {"step": step, "adapter": _rel(adapter, self.run_dir), "limit": self.tc["eval_limit"],
               "results_file": _rel(results, self.run_dir) if results else None,
               "wall_seconds": round(out["wall_seconds"], 1), "dataset_revisions": out.get("dataset_revisions"),
               "grading_timeouts": out.get("grading"), "evals": out["summary"]}
        data.append_jsonl(self.run_dir / EVALS, [row])
        for name, e in row["evals"].items():
            logger.info("eval step %d %s: %s = %s (n=%s, truncation %s, finished accuracy %s)", step, name,
                        e.get("metric"), e.get("score"), e.get("n"), e.get("truncation_rate"),
                        e.get("finished_accuracy"))
        return row

    # -- the step

    def sample_batch(self, s: int, timings: Counter) -> tuple[list[dict], dict]:
        """Steps 1-3 of rollout step s: save the policy adapter for vLLM (adapter_current/), sample P x G with the
        prompt order and rollout seeds of train.seed, grade. Returns (items, {adapter_id, generation, grading}).
        Phase B samples its steps, and B3 its warm-up, through here too."""
        # 1. vLLM samples with exactly the weights being trained
        with _timer(timings, "save"):
            adapter_dir = checkpoint.save_adapter(self.model, self.run_dir / ADAPTER_CURRENT, atomic=False,
                                                  selected_adapters=self.save_adapters)
            adapter_id = rollout.adapter_sha256(adapter_dir)

        # 2. P prompts x G rollouts, 3. rewards
        examples = [self.by_id[i] for i in self.schedule.step_ids(s)]
        s_ids, t_ids = self.encode(examples)
        seeds = [rollout_seed(self.seed, s, ex["id"]) for ex in examples]
        with _timer(timings, "generate"):
            outs = rollout.sample(self.llm, s_ids, self.cfg, n=self.tc["rollouts_per_prompt"], seed=seeds,
                                  lora_path=adapter_dir, return_logprobs=True)
        before = self.grader.counts()
        with _timer(timings, "grade"):
            rewards, statuses = grade_rollouts(self.grader, outs, examples)
        grading_counts = {k: v - before.get(k, 0) for k, v in self.grader.counts().items()}
        items = []
        for i, (ex, samples) in enumerate(zip(examples, outs)):
            for j, sample in enumerate(samples):
                items.append({
                    "prompt_id": ex["id"], "sample_idx": j, "source": ex["source"], "level": ex["level"],
                    "rollout_seed": seeds[i], "student_prompt_ids": s_ids[i], "teacher_prompt_ids": t_ids[i],
                    "completion_token_ids": list(sample["token_ids"]), "text": sample["text"],
                    "finish_reason": sample["finish_reason"], "truncated": sample["finish_reason"] == "length",
                    "sampler_logprobs": list(sample["logprobs"]), "reward": rewards[i][j],
                    "grade_status": statuses[i][j], "p_hat": ex.get("p_hat"),
                })
        return items, {"adapter_id": adapter_id, "generation": outs.stats, "grading": grading_counts}

    def opsd_pass(self, s: int, items: Sequence[Mapping], timings: Counter) -> dict:
        """Steps 4-5: per token-budget micro-batch, the teacher's logits (adapter off, no grad) and the student's
        (adapter on, grad) -> losses.opsd_backward, which accumulates the un-normalized gradient; D, r, logp_s and
        logp_t go into each item. Returns the step's sums for the deferred normalization (opsd_update)."""
        tc = self.tc
        batches = micro_batches(items, tc["micro_batch_tokens"])
        n_tokens, sum_D, sum_c, sum_cD = 0, 0.0, 0.0, 0.0
        for b, idx in enumerate(batches):
            sub = [items[i] for i in idx]
            completions = [it["completion_token_ids"] for it in sub]
            s_prompts = [it["student_prompt_ids"] for it in sub]
            if s == 0 and b == 0:
                self.check_adapter_identity(s_prompts, completions)
            with _timer(timings, "teacher", sync=self.cuda):
                t_logits, mask = policy_logits(self.model, [it["teacher_prompt_ids"] for it in sub], completions,
                                               adapter=False, grad=False)
            with _timer(timings, "student_fwd_bwd", sync=self.cuda):
                s_logits, _ = policy_logits(self.model, s_prompts, completions, adapter=True, grad=True)
                targets = scoring.completion_targets(completions, device=mask.device)
                stats = losses.opsd_backward(s_logits, t_logits, mask, targets, self.arm, tc["chunk_size"],
                                             tau=self.tau)
                del s_logits, t_logits
            n_tokens += stats.n_tokens
            sum_D += stats.sum_D
            sum_c += stats.sum_c  # sq's normalizer C: sum D uncapped (the same floats as sum_D)
            sum_cD += stats.sum_cD
            per_token = {name: getattr(stats, name).cpu().numpy() for name in ("D", "r", "logp_s", "logp_t")}
            for j, it in enumerate(sub):
                n = len(it["completion_token_ids"])
                for name, values in per_token.items():
                    it[name] = values[j, :n].copy()
            del stats, mask, targets
        self.model.eval()
        return {"n_tokens": n_tokens, "sum_D": sum_D, "sum_c": sum_c, "sum_cD": sum_cD, "n_micro_batches": len(batches)}

    def opsd_update(self, s: int, items: Sequence[Mapping], probe: Mapping, opsd: Mapping,
                    timings: Counter) -> tuple[float, float, float]:
        """Step 6: the sampler-gap stop (before any update), deferred normalization -> clip -> the non-finite guards
        -> AdamW -> scheduler -> zero_grad. Returns (loss, pre-clip gradient norm, lr of the update)."""
        tc, step = self.tc, s + 1
        n_batches = opsd["n_micro_batches"]
        gap = sampler_gap(items)  # measured before the update: a gap above train.sampler_gap_stop stops the run
        if self.gap_stop is not None and gap is not None and not gap <= self.gap_stop:  # NaN stops too
            self.stop_before_update(s, items, probe, n_batches, {
                "reason": "sampler_gap", "step": step, "value": gap, "threshold": self.gap_stop},
                f"the sampler gap is {gap:.4g} nats, above train.sampler_gap_stop={self.gap_stop}: vLLM is not "
                "sampling with the weights being trained (a stale or wrong adapter)")
        with _timer(timings, "optimizer", sync=self.cuda):
            step_loss = losses.loss_value(self.arm, opsd["n_tokens"], opsd["sum_D"], opsd["sum_cD"], opsd["sum_c"])
            if self.stop_rise is not None and not math.isfinite(step_loss):
                self.stop_non_finite(s, items, probe, n_batches, loss=step_loss, grad_norm=None)
            losses.finalize_grads(self.params, self.arm, opsd["n_tokens"], opsd["sum_c"])
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, tc["grad_clip"]))
            if self.stop_rise is not None and not math.isfinite(grad_norm):
                self.stop_non_finite(s, items, probe, n_batches, loss=step_loss, grad_norm=grad_norm)
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"step {step}: the gradient norm is {grad_norm}")
            lr = float(self.optimizer.param_groups[0]["lr"])
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            if self.cuda:
                torch.cuda.empty_cache()
        return step_loss, grad_norm, lr

    def step(self, s: int) -> dict:
        tc, cfg, run_dir = self.tc, self.cfg, self.run_dir
        step = s + 1
        timings: Counter = Counter(dict.fromkeys(TIMING_KEYS, 0.0))
        started = time.perf_counter()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        items, sampled = self.sample_batch(s, timings)
        adapter_id = sampled["adapter_id"]

        if s == 0:  # the fixed probe set: the first rollouts of step 0
            self.probe_set = [{k: it[k] for k in probe_schema().names} for it in items[: tc["probe_rollouts"]]]
            _write_parquet(self.probe_set, probe_schema(), run_dir / PROBE_SET)
        probe = self.no_probe()
        if s % tc["probe_every"] == 0:
            with _timer(timings, "probe", sync=self.cuda):
                probe = self.probes(items, s)
        # the guard decides at the probe; the step still completes, then the run stops after it
        rise = probe_rise(self.probe_history, s, self.stop_rise) if probe["probe_D"] is not None else None

        # 4-5. micro-batches: teacher scores (no grad), student forward + closed-form backward; 6. the update
        opsd = self.opsd_pass(s, items, timings)
        _, grad_norm, lr = self.opsd_update(s, items, probe, opsd, timings)
        memory = gpu_memory() if self.cuda else {"peak_gpu_mem_gb": None, "gpu_mem_used_gb": None}

        # 7. per-rollout outputs
        for it in items:
            it["answer"] = scoring.answer_token_mask(it["completion_token_ids"], self.tok)
        summary = summarize_step(items, self.arm, self.tau)
        if self.teacher_thinking:
            summary.update(thinking_stats(items))
        temperature = cfg["sampling"]["temperature"]
        _write_parquet([{
            "arm": self.arm, "seed": self.seed, "step": s, "prompt_id": it["prompt_id"],
            "sample_idx": it["sample_idx"], "source": it["source"], "level": it["level"],
            "rollout_seed": it["rollout_seed"], "student_prompt_ids": it["student_prompt_ids"],
            "completion_token_ids": it["completion_token_ids"], "completion_len": len(it["completion_token_ids"]),
            "finish_reason": it["finish_reason"], "truncated": it["truncated"], "reward": it["reward"],
            "grade_status": it["grade_status"], "text": it["text"], "temperature": temperature,
            "sampler_logprobs": it["sampler_logprobs"], "student_logprob_sampled": it["logp_s"].tolist(),
            "teacher_logprob_sampled": it["logp_t"].tolist(), "D": it["D"].tolist(), "adapter_id": adapter_id,
        } for it in items], rollout_schema(), run_dir / ROLLOUTS_DIR / f"{step_name(s)}.parquet")
        data.append_jsonl(run_dir / TOP_TOKENS, [{
            "step": step, "rollout_step": s,
            "tokens": top_tokens(items, self.tok, tc["top_tokens"], tc["top_tokens_context"], self.tau),
        }])

        # 8. adapter checkpoint and evals, recorded in the metrics row
        if needs_adapter(step, tc):
            with _timer(timings, "save"):
                checkpoint.save_adapter(self.model, run_dir / ADAPTERS_DIR / step_name(step))
        if step in tc["eval_steps"]:
            with _timer(timings, "eval"):
                self.evaluate(step)

        row = {"step": step, "rollout_step": s, "arm": self.arm, "seed": self.seed, "lr": lr, **summary,
               **truncation_counts(items, cfg["sampling"]["max_new_tokens"]),
               "grad_norm_preclip": grad_norm, "clipped": grad_norm > tc["grad_clip"], **probe,
               "new_tokens": sampled["generation"]["new_tokens"],
               "new_tokens_per_s": sampled["generation"]["new_tokens_per_s"],
               "n_micro_batches": opsd["n_micro_batches"], "grading": sampled["grading"], **memory,
               "adapter_id": adapter_id,
               "rollout_sha": rollout.rollout_sha(items),
               "prompt_ids_sha": rollout.prompt_ids_sha(self.schedule.step_ids(s)), "by_group": group_metrics(items)}
        if rise is not None:
            row["early_stop"] = {**rise, "update_applied": True, "state_step": step}
        row.update(timings={k: round(v, 3) for k, v in timings.items()},
                   wall_seconds=round(time.perf_counter() - started, 2), finished_at=runmeta.now_iso())
        # The row goes out before the resume state of this step: a crash in between redoes the step and
        # replaces the row (reset_after), so rows and states never disagree.
        data.append_jsonl(run_dir / METRICS, [row])
        self.log_row(row)

        # fork / resume states and Hub pushes; their time is written into the row afterwards
        extra: Counter = Counter()
        if step == tc["fork_step"]:
            with _timer(extra, "save"):
                self.save_state(run_dir / fork_name(step), step)
        if step % tc["checkpoint_every"] == 0 or step == tc["steps"] or rise is not None:
            with _timer(extra, "save"):
                self.save_state(run_dir / RESUME_DIR, step)
        push, include_resume = push_plan(step, cfg)
        if push and self.hub.repo and rise is None:  # a stop is pushed, with resume/, by train()
            extra["push"] += self.hub.push(f"phaseA {run_name(cfg)} step {step}", include_resume=include_resume)
        if extra:
            for key, value in extra.items():
                timings[key] += value
            row["timings"] = {k: round(v, 3) for k, v in timings.items()}
            row["wall_seconds"] = round(time.perf_counter() - started, 2)
            keep = [r for r in read_rows(run_dir / METRICS) if r.get("step") != step]
            _rewrite_rows(run_dir / METRICS, [*keep, row])
        if rise is not None:
            raise EarlyStopped(
                f"early stop after step {step}: probe_D {rise['probe_D']:.4f} is {100 * rise['rise']:.1f}% above its "
                f"running minimum {rise['running_min']:.4f} over the earlier probes (more than "
                f"train.stop_on_probe_rise={self.stop_rise}). The state after step {step} is in {RESUME_DIR}/ and "
                "pushed; to continue past it, rerun with train.stop_on_probe_rise=null.", row["early_stop"])
        return row

    def stop_non_finite(self, s: int, items: Sequence[Mapping], probe: Mapping, n_batches: int, *, loss: float,
                        grad_norm: float | None) -> None:
        """The early-stop guard on a non-finite loss or gradient norm (train.stop_on_probe_rise set)."""
        self.stop_before_update(
            s, items, probe, n_batches, {"reason": "non_finite", "step": s + 1, "loss": loss,
                                         "grad_norm_preclip": grad_norm},
            f"the loss is {loss} and the pre-clip gradient norm {'not computed' if grad_norm is None else grad_norm}",
            loss=loss, grad_norm_preclip=grad_norm)

    def stop_before_update(self, s: int, items: Sequence[Mapping], probe: Mapping, n_batches: int, info: Mapping,
                           why: str, **fields) -> None:
        """Stop the run before step s+1's update: the update is not applied; a metrics row with ``info`` (+ the
        update_applied and state_step fields) as early_stop, and a resume state after the previous step (s updates),
        are written; then EarlyStopped, which train() records in run_meta and pushes (exit code 3)."""
        step = s + 1
        self.optimizer.zero_grad(set_to_none=True)
        info = {**info, "update_applied": False, "state_step": s}
        data.append_jsonl(self.run_dir / METRICS, [{
            "step": step, "rollout_step": s, "arm": self.arm, "seed": self.seed, **fields,
            "sampler_gap": sampler_gap(items), **probe, "n_tokens": sum(len(it.get("D", ())) for it in items),
            "n_sequences": len(items), "n_micro_batches": n_batches, "rollout_sha": rollout.rollout_sha(items),
            "early_stop": info, "finished_at": runmeta.now_iso()}])
        self.save_state(self.run_dir / RESUME_DIR, s)
        raise EarlyStopped(f"early stop at step {step}: {why}; the update was not applied. The state after step {s} "
                           f"is in {RESUME_DIR}/ and pushed.", info)

    def log_row(self, row: Mapping) -> None:
        logger.info("step %d/%d [%s s%d] loss %.4f D %.4f grad %.3f%s reward %.3f trunc %.3f len %.0f gap %.3f "
                    "(%d micro-batches, %.1fs, peak %s GB)", row["step"], self.tc["steps"], self.arm, self.seed,
                    row["loss"], row["token_mean_D"] or 0.0, row["grad_norm_preclip"],
                    " (clipped)" if row["clipped"] else "", row["reward_mean"] or 0.0, row["truncation_rate"] or 0.0,
                    row["mean_completion_len"] or 0.0, row["sampler_gap"] or 0.0, row["n_micro_batches"],
                    row["wall_seconds"], row["peak_gpu_mem_gb"])
        gap = row.get("sampler_gap")
        if gap is not None and gap > self.tc["sampler_gap_warn"]:
            logger.warning("step %d: sampler_gap %.3f > %.3f nats (signed %.3f): vLLM may be sampling with a stale "
                           "or base adapter", row["step"], gap, self.tc["sampler_gap_warn"], row["sampler_gap_signed"])

    def run(self, start: int) -> dict:
        for s in range(start, self.tc["steps"]):
            row = self.step(s)
            self.totals["steps"] += 1
            self.totals["new_tokens"] += row["new_tokens"]
            self.totals["generation_seconds"] += row["timings"]["generate"]
            if self.wandb is not None:
                self.wandb.log(_numbers(row), step=row["step"])
        return dict(self.totals)


def _numbers(row: Mapping, prefix: str = "") -> dict:
    """Numeric fields of a metrics row, nested dicts flattened with '/', for W&B."""
    out = {}
    for key, value in row.items():
        if isinstance(value, Mapping):
            out.update(_numbers(value, f"{prefix}{key}/"))
        elif _is_number(value) or isinstance(value, bool):
            out[f"{prefix}{key}"] = value
    return out


def _start_wandb(project: str, cfg: Mapping, run_dir: Path, chash: str):
    try:
        import wandb
    except ImportError:
        raise SystemExit("--wandb needs the wandb package: pip install -e '.[wandb]'") from None
    name = f"phaseA-{run_name(cfg)}"
    return wandb.init(project=project, name=name, group="phaseA", config=dict(cfg), dir=str(run_dir),
                      id=f"{name}-{chash[:8]}", resume="allow")


# ---------------------------------------------------------------------------------------------- driver


def train(cfg: Mapping, *, config_path: str = DEFAULT_CONFIG, overrides: Sequence[str] = (),
          hf_repo: str | None = None, wandb_project: str | None = None, allow_env_change: bool = False) -> dict:
    """Run one Phase A run, or resume it from run_dir/resume/. Returns totals for timing.json.

    A resume must run in the environment of the run's first session (runmeta.check_session_env: Python, torch, vLLM,
    transformers, PEFT, eval-anything's commit, math-verify, GPU and backend) unless ``allow_env_change``."""
    validate_config(cfg)
    cfg = copy.deepcopy(dict(cfg))
    tc = cfg["train"]
    arm, seed = tc["arm"], tc["seed"]
    run_dir = run_dir_for(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    check_run_dir(run_dir, arm, seed, tc.get("sq_weight_cap_nats"), bool(tc.get("teacher_thinking", False)))
    name = run_name(cfg)
    hub = Hub(hf_repo, run_dir, f"phaseA/{name}")
    hub.check()

    pool, pool_stats = load_pool(cfg)
    probe_rows, probe_info = load_probe_file(cfg)
    needed = tc["steps"] * tc["prompts_per_step"]
    if needed > len(pool):
        logger.warning("%d steps x %d prompts = %d > %d pool prompts: the order wraps into a new shuffle per epoch",
                       tc["steps"], tc["prompts_per_step"], needed, len(pool))
    chash = config_hash(cfg)
    git = runmeta.git_info()
    state = resume_point(run_dir, cfg, arm=arm, seed=seed, chash=chash, pool_fingerprint=pool_stats["fingerprint"],
                         git=git)
    start = int(state["step"]) if state else 0
    history = start_history(run_dir)
    env = runmeta.session_env()
    env_changes = (runmeta.check_session_env(history, env, allow=allow_env_change, where=str(run_dir))
                   if state is not None else [])
    if state is None and (run_dir / METRICS).exists():
        logger.warning("%s has outputs but no resume state: starting again from step 0 and replacing them", run_dir)
    reset_after(run_dir, start)
    if start == 0:
        row, problems = step0_eval_row(cfg)
        if row is not None:
            data.append_jsonl(run_dir / EVALS, [row])
        else:
            logger.warning("no step-0 row in evals.jsonl: %s does not match this run: %s", tc["step0_eval"],
                           "; ".join(problems))

    meta = runmeta.collect(cfg, stage=STAGE, config_path=config_path, overrides=overrides, with_platform=False)
    meta.update(status="running", phaseA={"run_dir": _rel(run_dir), "config_hash": chash,
                                          "hash_version": HASH_VERSION, "pool": pool_stats, "start_step": start,
                                          "hf_path": hub.path_in_repo if hf_repo else None, "probe_file": probe_info},
                resume_history=[*history, {"start_step": start, "commit": git.get("commit"), "dirty": git.get("dirty"),
                                           "started_at": meta["started_at"], "env": env,
                                           "allow_env_change": allow_env_change, "env_changes": env_changes}])
    runmeta.write_stage_meta(run_dir, meta)
    wandb_run = _start_wandb(wandb_project, cfg, run_dir, chash) if wandb_project else None
    wall = time.time()
    try:
        # Grading workers first (slow start-up overlaps engine load), then vLLM, then the training model: vLLM's
        # engine must start before this process touches the GPU.
        with grading.GradingPool(cfg) as grader:
            llm = rollout.make_llm(cfg, enable_lora=True)
            model = build_policy(cfg, chplatform.device())
            trainer = Trainer(cfg, run_dir, llm=llm, tokenizer=llm.get_tokenizer(), grader=grader, model=model,
                              pool=pool, pool_stats=pool_stats, chash=chash, hub=hub, wandb_run=wandb_run, git=git,
                              probe_rows=probe_rows)
            if state is not None:
                trainer.restore(run_dir / RESUME_DIR)
            totals = trainer.run(start)
    except EarlyStopped as stop:
        meta.update(status="stopped", early_stop=stop.info, finished_at=runmeta.now_iso(),
                    platform=chplatform.platform_info())
        runmeta.write_stage_meta(run_dir, meta)
        hub.push(f"phaseA {name} stopped at step {stop.info['step']}", include_resume=True)
        raise
    except BaseException as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:2000], finished_at=runmeta.now_iso(),
                    platform=chplatform.platform_info())
        runmeta.write_stage_meta(run_dir, meta)
        hub.push(f"phaseA {name} failed", include_resume=False)
        raise
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    seconds = totals.get("generation_seconds", 0.0)
    entry = {"wall_seconds": round(time.time() - wall, 1), "start_step": start, "steps_done": totals.get("steps", 0),
             "new_tokens": totals.get("new_tokens", 0), "generation_seconds": round(seconds, 1),
             "new_tokens_per_s": round(totals.get("new_tokens", 0) / seconds, 1) if seconds else 0.0,
             "finished_at": runmeta.now_iso()}
    runmeta.update_timing(run_dir, STAGE, entry)
    meta.update(status="done", finished_at=entry["finished_at"], wall_seconds=entry["wall_seconds"],
                platform=chplatform.platform_info())
    runmeta.write_stage_meta(run_dir, meta)
    hub.push_meta(f"phaseA {name} done")  # the last step's push went out before the final status
    logger.info("Phase A %s: steps %d..%d done in %.1f min; outputs in %s", name, start + 1, tc["steps"],
                entry["wall_seconds"] / 60, run_dir)
    return totals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scripts/train_opsd.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides, e.g. train.arm=sq")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config file (default {DEFAULT_CONFIG})")
    parser.add_argument("--hf_repo", default=None,
                        help="private HF dataset repo (user/name): push run_dir to phaseA/<arm>-s<seed> "
                             "(phaseA/sqcap-s<seed> with train.sq_weight_cap_nats, -tthink- before s<seed> with "
                             "train.teacher_thinking)")
    parser.add_argument("--wandb", action="store_true",
                        help="mirror metrics to Weights & Biases (optional: pip install -e '.[wandb]')")
    parser.add_argument("--wandb_project", default="critic-handoff")
    parser.add_argument("--allow_dirty", action="store_true",
                        help="start even if the git tree has uncommitted changes (run_meta records git diff --stat)")
    parser.add_argument("--allow_env_change", action="store_true",
                        help="resume even if Python, torch, vLLM, transformers, PEFT, eval-anything, math-verify, the "
                             "GPU or the backend differ from the run's first session (recorded in resume_history)")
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
        validate_config(cfg)
    except ConfigError as exc:
        parser.error(str(exc))
    try:
        runmeta.require_clean_tree(args.allow_dirty)
    except runmeta.DirtyTreeError as exc:
        logger.error("%s", exc)
        return 2
    try:
        train(cfg, config_path=args.config, overrides=args.overrides, hf_repo=args.hf_repo,
              wandb_project=args.wandb_project if args.wandb else None, allow_env_change=args.allow_env_change)
    except (ResumeError, runmeta.EnvChangeError, ProbeFileError, data.PoolFingerprintError) as exc:
        logger.error("%s", exc)
        return 2
    except EarlyStopped as exc:
        logger.error("%s", exc)
        return EXIT_EARLY_STOP
    return 0
