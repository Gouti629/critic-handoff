"""The sideways critic (Phase A -> critic -> Phase B): train a value model offline on a Phase A trunk's rollouts,
pick its learning rate, and decide whether Phase B can fork at K with it.

  python scripts/train_critic.py --run van-s0 --hf_repo USER/REPO        full grid (README, "Critic")
  python scripts/train_critic.py --run van-s1 --lrs 3e-05 --hf_repo ...  another trunk, the LR selected on seed 0
  python scripts/train_critic.py --run van-s0 --smoke --hf_repo ...      A100 smoke test (~10 min, no push)

Every number is in configs/critic.yaml. The pipeline:
  0. pull this critic's own outputs that are missing locally (resume after a disconnect). A finished critic (every
     LR of the plan done and the window's critic_eval.json written) stops here: its recorded selection and
     decision are logged, and nothing is evaluated, written or pushed (recorded_critic)
  1. pull what is missing from the Hub: the window's rollouts/step_XXXX.parquet, adapters/step_00K0, the trunk's
     metrics.jsonl and run_meta.json
  2. held-out targets, in a child process (vLLM's GPU memory goes when it exits): heldout_samples samples per
     critic_heldout prompt from the fork adapter, graded in the GradingPool -> heldout_pK.parquet, p_hat_K
  3. per LR, a chronological replay of the window (critic.ValueModel, train_on_items): each rollout step's
     training prompts shuffled into minibatches_per_step minibatches, each prompt with all of its rollouts, 1
     epoch; online_pre_update_ metrics from each minibatch's own forward pass, before its update (progressive
     validation on the training stream); checkpoint, validation and held-out EVs and a resume state every
     checkpoint_every rollout steps; manifest.json records what the LR directory's results depend on
  4. selection: the lowest final validation token MSE, the smaller LR within selection_tolerance (never the
     held-out prompts)
  5. final evaluation of the selected critic on heldout_pK -> critic_eval.json
  6. the pre-registered decision, printed with the exact next command (never run automatically)
  7. Hub push: metrics, evals, selection, critic_eval, heldout_pK, the selected LR's checkpoints, the other LRs'
     final checkpoints, and the selected LR's resume state

Steps: rollout step s is rollouts/step_{s:04d}.parquet, sampled after s policy updates. Checkpoint step_00NN is the
critic after training on rollout steps < NN (window lo..NN-1), so window 0-49 checkpoints at 10, 20, ..., 50.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from critic_handoff import (
    batching,
    checkpoint,
    data,
    grading,
    losses,
    prompts,
    rollout,
    runmeta,
    scoring,
    stats,
    train_opsd,
)
from critic_handoff import platform as chplatform
from critic_handoff.config import ConfigError, dataset_revisions, derive_seed, load_config, repo_root, resolve_path
from critic_handoff.config import revisions as config_revisions
from critic_handoff.critic import HEAD_WEIGHTS, ValueModel

logger = logging.getLogger("critic")

DEFAULT_CONFIG = "configs/critic.yaml"
STAGE = "critic"
METRICS = "metrics.jsonl"
EVALS = "evals.jsonl"
CHECKPOINTS = "checkpoints"
RESUME = "resume"
SELECTION = "selection.json"
CRITIC_EVAL = "critic_eval.json"
CRITIC_EVAL_PROMPTS = "critic_eval_prompts.parquet"  # per prompt: id, source, level, p_hat_K, base p_hat, V(s_0)
MANIFEST = "manifest.json"  # per LR directory: what its results depend on (Replay.check_manifest)
# The code a replay or its resume runs: a finished or resumable LR directory is refused if any of these differ between
# the commit it started at and HEAD (check out that commit to continue it). Not listed: held-out generation-only
# modules (rollout, grading, prompts, data's pool loading); the manifest holds heldout_pK.parquet's sha256 instead.
CRITIC_CODE = tuple(f"src/critic_handoff/{name}" for name in (
    "critic.py",        # ValueModel: adapter "v" and value head, the forward that gives V(s_t), save/load
    "train_critic.py",  # the replay: data loading, validation split, minibatches, training step, resume
    "losses.py",        # value_loss, normalize_grads
    "stats.py",         # the metrics written into the LR directory (metrics.jsonl, evals.jsonl)
    "scoring.py",       # load_model and prepare_inputs: how the base model is built and fed
    "batching.py",      # token-budget micro-batches
    "train_opsd.py",    # lora_config (adapter "v"), warmup_factor (scheduler), rollout paths, row resets on resume
    "checkpoint.py",    # save_state / load_state / recover (resume states), adapter parameter names
    "config.py",        # derive_seed: adapter-init, minibatch-shuffle and validation-split seeds; config loading
    "platform.py",      # device(): where the model and every forward pass run
))
EVAL_SPEEDUP = 3.0  # projections: a no-grad forward vs a checkpointed forward + backward, per token
ROLLOUT_COLUMNS = ("step", "prompt_id", "sample_idx", "source", "student_prompt_ids", "completion_token_ids",
                   "reward", "truncated", "student_logprob_sampled", "teacher_logprob_sampled")
LOCAL_ONLY = ("*.tmp/**", "**/*.tmp/**", "*.old/**", "**/*.old/**")  # never uploaded
# critic.* settings that do not change a replay's trajectory: a resume may change them.
OPERATIONAL_KEYS = ("trunk_root", "out_root", "smoke_root", "window", "fork_step", "lrs", "micro_batch_tokens",
                    "min_micro_batch_tokens", "gradient_checkpointing", "checkpoint_every", "heldout_samples",
                    "heldout_file", "selection_tolerance", "gate_ev", "bottleneck_ev", "ladder", "position_bins",
                    "relative_bins", "calibration_bins", "bootstrap_replicates", "bootstrap_seed", "smoke")
_OOM = tuple(e for e in {getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)}
             if e is not None)
_MISSING = object()


class ResumeError(RuntimeError):
    """A resume state or output directory belongs to another run, window, LR or config."""


class HeldoutLeakError(RuntimeError):
    """A critic_heldout prompt appears among the training or validation rollouts."""


# ------------------------------------------------------------------------------------------------ config


def validate_config(cfg: Mapping) -> None:
    cc = cfg.get("critic")
    if not isinstance(cc, Mapping):
        raise ConfigError("a critic config needs a critic section (see configs/critic.yaml)")

    def number(key, low=None, strict=False, where=cc, prefix="critic"):
        value = where.get(key)
        if not train_opsd._is_number(value):
            raise ConfigError(f"{prefix}.{key} must be a number, got {value!r} (YAML reads 1e-5 as a string: "
                              "write 1.0e-5)")
        if low is not None and (value <= low if strict else value < low):
            raise ConfigError(f"{prefix}.{key} must be {'>' if strict else '>='} {low}, got {value!r}")

    def integer(key, low, where=cc, prefix="critic"):
        value = where.get(key)
        if not (train_opsd._is_int(value) and value >= low):
            raise ConfigError(f"{prefix}.{key} must be an integer >= {low}, got {value!r}")

    def window(value, what):
        if not (isinstance(value, list) and len(value) == 2 and all(train_opsd._is_int(v) for v in value)
                and 0 <= value[0] <= value[1]):
            raise ConfigError(f"{what} must be [lo, hi] with 0 <= lo <= hi, got {value!r}")

    window(cc.get("window"), "critic.window")
    integer("fork_step", 1)
    if cc["window"][1] >= cc["fork_step"]:
        raise ConfigError(f"critic.window {cc['window']} must end before critic.fork_step={cc['fork_step']}")
    lrs = cc.get("lrs")
    if not (isinstance(lrs, list) and lrs and all(train_opsd._is_number(x) and x > 0 for x in lrs)):
        raise ConfigError(f"critic.lrs must be a list of positive numbers (write 1.0e-5), got {lrs!r}")
    for key in ("head_lr_mult", "eps", "grad_clip"):
        number(key, 0, strict=True)
    number("weight_decay", 0)
    number("head_init_bias")
    number("selection_tolerance", 0)
    number("gate_ev")
    number("bottleneck_ev")
    betas = cc.get("betas")
    if not (isinstance(betas, list) and len(betas) == 2 and all(train_opsd._is_number(b) and 0 <= b < 1
                                                                for b in betas)):
        raise ConfigError(f"critic.betas must be two numbers in [0, 1), got {betas!r}")
    for key, low in (("warmup_steps", 0), ("minibatches_per_step", 1), ("val_prompts_per_step", 1),
                     ("micro_batch_tokens", 1), ("min_micro_batch_tokens", 1), ("checkpoint_every", 1),
                     ("heldout_samples", 2), ("relative_bins", 1), ("calibration_bins", 1),
                     ("bootstrap_replicates", 1), ("bootstrap_seed", 0)):
        integer(key, low)
    if cc["min_micro_batch_tokens"] > cc["micro_batch_tokens"]:
        raise ConfigError("critic.min_micro_batch_tokens must be <= critic.micro_batch_tokens")
    if not isinstance(cc.get("gradient_checkpointing"), bool):
        raise ConfigError("critic.gradient_checkpointing must be true or false")
    edges = cc.get("position_bins")
    if not (isinstance(edges, list) and len(edges) >= 2 and all(train_opsd._is_int(e) for e in edges)
            and all(b > a for a, b in zip(edges, edges[1:]))):
        raise ConfigError(f"critic.position_bins must be increasing integers, got {edges!r}")
    for key in ("trunk_root", "out_root", "smoke_root", "heldout_file"):
        if not (isinstance(cc.get(key), str) and cc[key]):
            raise ConfigError(f"critic.{key} must be a path")
    ladder = cc.get("ladder")
    if not (isinstance(ladder, list) and ladder and all(isinstance(r, Mapping) for r in ladder)):
        raise ConfigError("critic.ladder must be a list of {fork_step, window} rungs")
    for i, rung in enumerate(ladder):
        integer("fork_step", 1, where=rung, prefix=f"critic.ladder[{i}]")
        window(rung.get("window"), f"critic.ladder[{i}].window")
    sm = cc.get("smoke")
    if not isinstance(sm, Mapping):
        raise ConfigError("critic.smoke must be a mapping (steps, lr, heldout_prompts, heldout_samples)")
    integer("steps", 1, where=sm, prefix="critic.smoke")
    integer("heldout_prompts", 1, where=sm, prefix="critic.smoke")
    integer("heldout_samples", 2, where=sm, prefix="critic.smoke")
    number("lr", 0, strict=True, where=sm, prefix="critic.smoke")


def config_payload(cfg: Mapping) -> dict:
    """What shapes a replay: model, LoRA, data pins, PROMPT_VERSION and critic.* outside OPERATIONAL_KEYS."""
    cc = {k: v for k, v in cfg["critic"].items() if k not in OPERATIONAL_KEYS}
    return {"model": cfg["model"], "lora": cfg["lora"], "revisions": config_revisions(cfg), "critic": cc,
            "prompt_version": prompts.PROMPT_VERSION}


def config_hash(cfg: Mapping) -> str:
    return hashlib.sha256(json.dumps(config_payload(cfg), sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def parse_window(text: str) -> tuple[int, int]:
    try:
        lo, hi = (int(x) for x in text.split("-"))
    except ValueError:
        raise ValueError(f"--window must look like LO-HI (e.g. 25-49), got {text!r}") from None
    if not 0 <= lo <= hi:
        raise ValueError(f"--window needs 0 <= LO <= HI, got {text!r}")
    return lo, hi


def parse_lrs(text: str) -> list[float]:
    try:
        lrs = [float(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"--lrs must be comma-separated numbers (e.g. 1e-5,3e-5), got {text!r}") from None
    if not lrs or any(not (lr > 0 and math.isfinite(lr)) for lr in lrs):
        raise ValueError(f"--lrs must be positive numbers, got {text!r}")
    return lrs


def lr_name(lr: float) -> str:
    return f"lr_{lr:g}"


def checkpoint_steps(window: Sequence[int], every: int) -> list[int]:
    """Checkpoint indices of a window: every ``every`` rollout steps consumed, and the end (hi + 1)."""
    lo, hi = window
    return [n for n in range(lo + 1, hi + 2) if n % every == 0 or n == hi + 1]


def lr_seed(trunk_seed: int, lr: float) -> int:
    """The critic's own seed (adapter init): derive_seed(trunk seed, "critic", lr)."""
    return derive_seed(trunk_seed, "critic", lr)


def shuffle_seed(trunk_seed: int, step: int) -> int:
    """Minibatch order within rollout step ``step``; the same for every LR (common random numbers)."""
    return derive_seed(trunk_seed, "critic", "shuffle", step)


def heldout_seed(trunk_seed: int, k: int, prompt_id: str) -> int:
    return derive_seed(trunk_seed, "critic", "heldout", k, prompt_id)


# ------------------------------------------------------------------------------------------------ plan


@dataclass
class Plan:
    """What one invocation does: which trunk, window, fork step and LRs, and where everything lives."""

    run: str
    window: tuple[int, int]
    k: int
    lrs: list[float]
    smoke: bool
    heldout_prompts: int | None  # None = all critic_heldout prompts
    heldout_samples: int
    trunk_dir: Path
    out_dir: Path  # <out_root>/<run>: heldout_pK.* and the window directories

    @property
    def window_dir(self) -> Path:
        return self.out_dir / f"w{self.window[0]}-{self.window[1]}"

    @property
    def final_step(self) -> int:
        return self.window[1] + 1

    @property
    def adapter_dir(self) -> Path:
        return self.trunk_dir / train_opsd.ADAPTERS_DIR / train_opsd.step_name(self.k)

    @property
    def heldout_path(self) -> Path:
        return self.out_dir / f"heldout_p{self.k}.parquet"

    def lr_dir(self, lr: float) -> Path:
        return self.window_dir / lr_name(lr)


def make_plan(cfg: Mapping, run: str, *, window: tuple[int, int] | None = None, k: int | None = None,
              lrs: Sequence[float] | None = None, smoke: bool = False) -> Plan:
    cc = cfg["critic"]
    lo, hi = window or tuple(cc["window"])
    k = int(k if k is not None else cc["fork_step"])
    grid = [float(x) for x in (lrs or cc["lrs"])]
    heldout_prompts, heldout_samples = None, cc["heldout_samples"]
    if smoke:
        sm = cc["smoke"]
        hi = lo + sm["steps"] - 1
        grid = [float(lrs[0])] if lrs else [float(sm["lr"])]
        heldout_prompts, heldout_samples = sm["heldout_prompts"], sm["heldout_samples"]
    if hi >= k:
        raise ValueError(f"window {lo}-{hi} must end before the fork step K={k}: rollouts of later policies would "
                         "leak the future into a critic handed over at K")
    if len(set(grid)) != len(grid):
        raise ValueError(f"duplicate learning rates in {grid}")
    root = resolve_path(cc["smoke_root"] if smoke else cc["out_root"])
    return Plan(run=run, window=(lo, hi), k=k, lrs=grid, smoke=smoke, heldout_prompts=heldout_prompts,
                heldout_samples=heldout_samples, trunk_dir=resolve_path(cc["trunk_root"]) / run, out_dir=root / run)


def trunk_identity(trunk_dir: Path, run: str) -> dict:
    """arm, seed, resolved config, git info and Phase A config hash of the trunk, from its run_meta.json (or arm
    and seed from the run name <arm>-s<seed>)."""
    stage = (runmeta.read_run_meta(trunk_dir).get("stages") or {}).get(train_opsd.STAGE) or {}
    tc = (stage.get("config") or {}).get("train") or {}
    if "seed" in tc:
        return {"arm": tc.get("arm"), "seed": int(tc["seed"]), "config": stage.get("config"),
                "git": stage.get("git"), "phaseA_config_hash": (stage.get(train_opsd.STAGE) or {}).get("config_hash"),
                "source": "run_meta.json"}
    arm, sep, seed = run.rpartition("-s")
    if not (sep and seed.isdigit()):
        raise ValueError(f"cannot tell the trunk seed of {run!r}: no {trunk_dir / runmeta.RUN_META} and the run name "
                         "is not <arm>-s<seed>")
    return {"arm": arm, "seed": int(seed), "config": None, "git": None, "phaseA_config_hash": None,
            "source": "run name"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_identity(cfg: Mapping, plan: Plan, trunk: Mapping, steps: Mapping[int, tuple[list, list]]) -> dict:
    """What an LR directory's results depend on, besides its LR and the critic code (manifest.json): the config,
    run, window and K, the trunk (arm, seed, git commit, Phase A config hash), the window's rollout files (sha256
    over each file's sha256, in step order), the validation split (sorted validation prompt ids) and the held-out
    targets (sha256 of heldout_pK.parquet)."""
    train_data = hashlib.sha256()
    for s in range(plan.window[0], plan.window[1] + 1):
        train_data.update(file_sha256(rollout_path(plan.trunk_dir, s)).encode("ascii"))
    val_ids = sorted({it["prompt_id"] for _, val in steps.values() for it in val})
    return {
        "config_hash": config_hash(cfg), "config": config_payload(cfg),
        "run": plan.run, "window": list(plan.window), "k": plan.k,
        "trunk": {"arm": trunk.get("arm"), "seed": trunk["seed"], "git_commit": (trunk.get("git") or {}).get("commit"),
                  "phaseA_config_hash": trunk.get("phaseA_config_hash")},
        "train_data_sha256": train_data.hexdigest(),
        "val_prompt_ids_sha256": hashlib.sha256(json.dumps(val_ids).encode("utf-8")).hexdigest(),
        "n_val_prompts": len(val_ids),
        "heldout_sha256": file_sha256(plan.heldout_path),
    }


def check_same_model_and_lora(cfg: Mapping, trunk: Mapping) -> None:
    """The critic must use the trunk policy's base model (revision) and LoRA settings."""
    tcfg = trunk.get("config")
    if not tcfg:
        logger.warning("no trunk run_meta.json: cannot check the critic's model and LoRA settings against the trunk")
        return
    diffs = [f"{key}: trunk {tcfg.get(key)!r}, critic {cfg[key]!r}" for key in ("model", "lora")
             if tcfg.get(key) is not None and dict(tcfg[key]) != dict(cfg[key])]
    if diffs:
        raise ValueError("the critic must share the trunk's base model and LoRA settings: " + "; ".join(diffs))


# -------------------------------------------------------------------------------------------------- data


def load_rollout_step(path: Path, step: int) -> list[dict]:
    """One rollouts/step_XXXX.parquet as critic items: ids, reward, and r_t = teacher - student log-prob."""
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    required = ("step", "prompt_id", "student_prompt_ids", "completion_token_ids", "reward")
    missing = [c for c in required if c not in names]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    rows = pq.read_table(path, columns=[c for c in ROLLOUT_COLUMNS if c in names]).to_pylist()
    items = []
    for row in rows:
        if row["step"] != step:
            raise ValueError(f"{path}: a row has step {row['step']}, expected {step}")
        n = len(row["completion_token_ids"])
        s, t = row.get("student_logprob_sampled"), row.get("teacher_logprob_sampled")
        r = None
        if s is not None and t is not None and len(s) == len(t) == n:
            r = np.asarray(t, dtype=np.float32) - np.asarray(s, dtype=np.float32)
        items.append({"step": step, "prompt_id": row["prompt_id"], "sample_idx": row.get("sample_idx"),
                      "source": row.get("source"), "student_prompt_ids": list(row["student_prompt_ids"]),
                      "completion_token_ids": list(row["completion_token_ids"]), "reward": int(row["reward"]),
                      "truncated": bool(row.get("truncated")), "r": r})
    return items


def rollout_path(trunk_dir: Path, step: int) -> Path:
    return trunk_dir / train_opsd.ROLLOUTS_DIR / f"{train_opsd.step_name(step)}.parquet"


def load_window(trunk_dir: Path, window: tuple[int, int]) -> dict[int, list[dict]]:
    """The window's rollout steps. Refuses a window where a prompt appears in more than one step: the per-step
    validation split would no longer be prompt-disjoint (Phase A's order repeats a prompt only in a later epoch)."""
    lo, hi = window
    out = {}
    for s in range(lo, hi + 1):
        path = rollout_path(trunk_dir, s)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing (pull it with --hf_repo, or check the window)")
        out[s] = load_rollout_step(path, s)
    steps_of: dict[str, set[int]] = defaultdict(set)
    for s, items in out.items():
        for it in items:
            steps_of[it["prompt_id"]].add(s)
    repeated = {pid: sorted(steps) for pid, steps in sorted(steps_of.items()) if len(steps) > 1}
    if repeated:
        shown = ", ".join(f"{pid} (steps {steps})" for pid, steps in list(repeated.items())[:5])
        raise ValueError(f"{len(repeated)} prompts appear in more than one rollout step of window {lo}-{hi}: {shown}. "
                         "Each prompt must be in exactly one step, or the per-step validation split is not "
                         "prompt-disjoint; refusing this window.")
    return out


def heldout_records(cfg: Mapping) -> list[dict]:
    """data/heldout.json's critic_heldout records ({id, source, level, p_hat}; p_hat from the Phase 0 base policy)."""
    path = resolve_path(cfg["critic"]["heldout_file"])
    heldout = json.loads(path.read_text(encoding="utf-8"))
    if heldout.get("revisions") is not None and heldout["revisions"] != config_revisions(cfg):
        raise ValueError(f"{path} was made at revisions {heldout['revisions']}, not the pinned "
                         f"{config_revisions(cfg)}: its ids would name other questions")
    records = [r if isinstance(r, Mapping) else {"id": r} for r in heldout.get("critic_heldout") or []]
    if not records:
        raise ValueError(f"{path} has no critic_heldout prompts")
    return [dict(r) for r in records]


def check_no_heldout_leak(steps: Mapping[int, Sequence[Mapping]], heldout_ids: set[str]) -> None:
    """Refuse to run if a critic_heldout prompt is among the training or validation rollouts."""
    leaked = sorted({it["prompt_id"] for items in steps.values() for it in items} & set(heldout_ids))
    if leaked:
        raise HeldoutLeakError(f"{len(leaked)} critic_heldout prompts are in the trunk's rollouts "
                               f"(training/validation): {leaked[:5]}. Refusing to train or evaluate the critic.")


def split_validation(items: Sequence[Mapping], step: int, trunk_seed: int, n_val: int) -> tuple[list, list]:
    """(training, validation): n_val of the step's prompts, with all their rollouts, held out (seeded per step,
    the same for every LR and window)."""
    prompt_ids = sorted({it["prompt_id"] for it in items})
    if len(prompt_ids) <= n_val:
        raise ValueError(f"rollout step {step} has {len(prompt_ids)} prompts; cannot hold out {n_val}")
    val = set(random.Random(derive_seed(trunk_seed, "critic", "val_split", step)).sample(prompt_ids, n_val))
    return [it for it in items if it["prompt_id"] not in val], [it for it in items if it["prompt_id"] in val]


def n_input_tokens(items: Sequence[Mapping]) -> int:
    return sum(len(it["student_prompt_ids"]) + len(it["completion_token_ids"]) for it in items)


# ----------------------------------------------------------------------------------------- forward passes


@dataclass
class TokenBudget:
    """Padded tokens per micro-batch; halved (down to ``floor``) after a CUDA out-of-memory error, for the rest
    of the run."""

    tokens: int
    floor: int
    halvings: int = 0

    def halve(self, where: str) -> None:
        new = self.tokens // 2
        if new < self.floor:
            raise RuntimeError(f"out of GPU memory at {self.tokens} tokens per micro-batch ({where}); "
                               f"critic.min_micro_batch_tokens is {self.floor}")
        logger.warning("CUDA out of memory (%s): micro-batch budget %d -> %d tokens; retrying", where, self.tokens, new)
        self.tokens = new
        self.halvings += 1


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def micro_batches(items: Sequence[Mapping], max_tokens: int) -> list[list[int]]:
    lengths = [(len(it["student_prompt_ids"]), len(it["completion_token_ids"])) for it in items]
    return batching.token_budget_batches(lengths, max_tokens, max(1, len(items)))


def _predict_once(value_model: ValueModel, items: Sequence[Mapping], max_tokens: int) -> list[np.ndarray]:
    out: list = [None] * len(items)
    for idx in micro_batches(items, max_tokens):
        sub = [items[i] for i in idx]
        V, _ = value_model.values([it["student_prompt_ids"] for it in sub],
                                  [it["completion_token_ids"] for it in sub], grad=False)
        V = V.float().cpu().numpy()
        for j, i in enumerate(idx):
            out[i] = V[j, : len(items[i]["completion_token_ids"])].copy()
        del V
    return out


def predict(value_model: ValueModel, items: Sequence[Mapping], budget: TokenBudget) -> list[np.ndarray]:
    """V(s_t) per item (float32, one value per completion token), no grad; OOM halves the budget and retries."""
    while True:
        try:
            return _predict_once(value_model, items, budget.tokens)
        except _OOM:
            pass  # leave the except block first: its traceback holds the failed pass's tensors
        _free_memory()
        budget.halve("evaluation forward")


def predict_states(value_model: ValueModel, prompt_ids: Sequence[Sequence[int]], budget: TokenBudget) -> np.ndarray:
    """V(s_0) per prompt from prompt-only forward passes, no grad."""
    while True:
        try:
            out = np.zeros(len(prompt_ids), dtype=np.float64)
            lengths = [(len(p), 0) for p in prompt_ids]
            for idx in batching.token_budget_batches(lengths, budget.tokens, max(1, len(prompt_ids))):
                v0 = value_model.state_values([prompt_ids[i] for i in idx]).float().cpu().numpy()
                out[idx] = v0
            return out
        except _OOM:
            pass
        _free_memory()
        budget.halve("held-out V(s_0) forward")


def _minibatch_backward(value_model: ValueModel, items: Sequence[Mapping], max_tokens: int):
    """Forward with grad + masked-MSE backward per micro-batch (gradient NOT normalized). Returns the per-item V
    (detached, from this forward), the summed squared error, the valid-token count and the micro-batch count."""
    values: list = [None] * len(items)
    sse, n_valid = 0.0, 0
    batches = micro_batches(items, max_tokens)
    for idx in batches:
        sub = [items[i] for i in idx]
        V, mask = value_model.values([it["student_prompt_ids"] for it in sub],
                                     [it["completion_token_ids"] for it in sub], grad=True)
        R = torch.tensor([float(it["reward"]) for it in sub], dtype=V.dtype, device=V.device)
        loss_sum, n = losses.value_loss(V, mask, R)
        loss_sum.backward()
        Vn = V.detach().float().cpu().numpy()
        for j, i in enumerate(idx):
            values[i] = Vn[j, : len(items[i]["completion_token_ids"])].copy()
        sse += float(loss_sum.detach())
        n_valid += n
        del V, mask, R, loss_sum
    return values, sse, n_valid, len(batches)


def minibatch_backward(value_model: ValueModel, optimizer, items: Sequence[Mapping], budget: TokenBudget):
    """_minibatch_backward of one optimizer minibatch, redone at half the micro-batch budget after a CUDA OOM (the
    failed attempt's partial gradient discarded first). Run it inside value_model.activated(). Phase B's critic
    updates use it too."""
    while True:
        try:
            return _minibatch_backward(value_model, items, budget.tokens)
        except _OOM:
            pass  # leave the except block first: its traceback holds the failed pass's tensors
        optimizer.zero_grad(set_to_none=True)
        _free_memory()
        budget.halve("training minibatch")


def ev_v0(items: Sequence[Mapping], values: Sequence[np.ndarray | None]) -> float | None:
    """EV of V(s_0) (each item's first value) against the mean reward of its prompt's rollouts among ``items``."""
    by_prompt: dict[str, list[float]] = defaultdict(list)
    for it in items:
        by_prompt[it["prompt_id"]].append(float(it["reward"]))
    kept = [(it, v) for it, v in zip(items, values) if v is not None and len(v)]
    return stats.explained_variance([float(np.mean(by_prompt[it["prompt_id"]])) for it, _ in kept],
                                    [float(v[0]) for _, v in kept])


def credit_agreement(items: Sequence[Mapping], values: Sequence[np.ndarray | None]) -> dict:
    """H5, two views of how V's credit agrees with the teacher's r_t (teacher - student log-prob of the sampled
    token), over the items that have r:
      td:  Spearman(r_t, delta_t), delta_t the TD error (stats.td_deltas)
      adv: Spearman(r_t, A_t), A_t = R - V(s_t), the sum of delta_j for j >= t (stats.td_advantages)
    Each pooled over all tokens, and as the mean of per-sequence Spearman over the n_seq sequences where it is
    defined (a constant vector has none: stats.spearman gives None)."""
    pairs = [(it, v) for it, v in zip(items, values)
             if v is not None and len(v) and it.get("r") is not None and len(it["r"]) == len(v)]
    out: dict = {}
    for view, signal in (("td", stats.td_deltas), ("adv", stats.td_advantages)):
        x = [signal(v, it["reward"]) for it, v in pairs]
        per_seq = [rho for rho in (stats.spearman(it["r"], xi) for (it, _), xi in zip(pairs, x)) if rho is not None]
        out[f"{view}_spearman_pooled"] = (stats.spearman(np.concatenate([it["r"] for it, _ in pairs]),
                                                         np.concatenate(x)) if pairs else None)
        out[f"{view}_spearman_seq_mean"] = float(np.mean(per_seq)) if per_seq else None
        out[f"{view}_n_seq"] = len(per_seq)
    return out


ONLINE = "online_pre_update_"


def online_metrics(items: Sequence[Mapping], values: Sequence[np.ndarray | None]) -> dict:
    """A rollout step's metrics from the V each minibatch computed before its own update, keys prefixed ONLINE.

    Progressive validation on the training stream: each prompt is scored before the critic has trained on it, but
    these are training prompts, not the held-out set. token_mse / token_ev: V(s_t) against R over the step's
    tokens; ev_v0 (ev_v0); v_mean; the two H5 views (credit_agreement) over all rollouts, and per rollout source
    (gsm8k / math, the rollout's source column) in h5_by_source.
    """
    kept = [(it, v) for it, v in zip(items, values) if v is not None and len(v)]
    out: dict = {"token_mse": None, "token_ev": None, "ev_v0": None, "v_mean": None}
    if kept:
        R = np.concatenate([np.full(len(v), float(it["reward"])) for it, v in kept])
        V = np.concatenate([np.asarray(v, dtype=np.float64) for _, v in kept])
        out.update(token_mse=stats.mse(R, V), token_ev=stats.explained_variance(R, V), v_mean=float(V.mean()),
                   ev_v0=ev_v0(items, values))
    out.update(credit_agreement(items, values))
    by_source: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        if it.get("source") is not None:
            by_source[it["source"]].append(i)
    out["h5_by_source"] = {src: credit_agreement([items[i] for i in idx], [values[i] for i in idx])
                           for src, idx in sorted(by_source.items())}
    return {ONLINE + key: value for key, value in out.items()}


def prompt_minibatches(items: Sequence[Mapping], minibatches: int, seed: int) -> list[list[int]]:
    """Item indices per minibatch, by prompt: the sorted prompt ids are shuffled with ``seed`` and np.array_split
    into ``minibatches`` groups, and each group takes all of its prompts' rollouts (prompt by prompt, each prompt's
    in item order). Which prompts share a minibatch does not depend on the order of ``items``. Groups left empty
    (fewer prompts than minibatches) are dropped."""
    by_prompt: dict = defaultdict(list)
    for i, it in enumerate(items):
        if it["prompt_id"] is None:
            raise ValueError(f"item {i} has no prompt_id: critic minibatches are built by prompt")
        by_prompt[it["prompt_id"]].append(i)
    prompt_ids = sorted(by_prompt)
    random.Random(seed).shuffle(prompt_ids)
    groups = [[i for k in chunk for i in by_prompt[prompt_ids[k]]]
              for chunk in np.array_split(np.arange(len(prompt_ids)), minibatches)]
    return [g for g in groups if g]


def train_on_items(value_model: ValueModel, optimizer, scheduler, items: Sequence[Mapping], *, grad_clip: float,
                   minibatches: int, seed: int, budget: TokenBudget) -> dict:
    """One epoch of critic training on ``items``: a replayed rollout step's training rollouts, or freshly
    generated ones (B3's warm-up critic on frozen pi_K rollouts). Items need student_prompt_ids,
    completion_token_ids, reward and prompt_id; r (teacher - student log-probs per token) is optional (H5).

    Minibatches are built by prompt (prompt_minibatches): the sorted prompt ids are shuffled with ``seed`` and split
    into ``minibatches`` groups, and all of a prompt's rollouts go to its group; with fewer prompts than
    ``minibatches``, the empty groups are skipped. Per minibatch, inside value_model.activated() (forward AND
    backward): forward with grad and masked-MSE backward per token-budget micro-batch; then the deferred
    normalization by the minibatch's valid tokens (exact however it is split), clip (pre-clip norm logged), AdamW,
    scheduler. The online_pre_update_ metrics (online_metrics) come from those same forward passes, before the
    minibatch's update. No prompt spans two minibatches, so every rollout's V is computed before any update on its
    prompt: progressive validation on the training stream (split by rollout, a prompt's rollouts in later
    minibatches would be scored after training on its other rollouts). A CUDA OOM discards the minibatch's partial
    gradient, halves ``budget`` and redoes the minibatch.
    """
    params = value_model.parameters()
    groups = prompt_minibatches(items, minibatches, seed)
    values: list = [None] * len(items)
    grad_norms, lrs, n_micro = [], [], 0
    lr_head = None
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    with value_model.activated():
        for g in groups:
            mb = [items[i] for i in g]
            mb_values, _sse, n_valid, n_batches = minibatch_backward(value_model, optimizer, mb, budget)
            n_micro += n_batches
            for i, v in zip(g, mb_values):
                values[i] = v
            if n_valid == 0:
                optimizer.zero_grad(set_to_none=True)
                continue
            losses.normalize_grads(params, n_valid, "critic gradient")
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"critic gradient norm is {grad_norm}")
            grad_norms.append(grad_norm)
            lrs.append(float(optimizer.param_groups[0]["lr"]))
            lr_head = float(optimizer.param_groups[-1]["lr"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    seconds = time.perf_counter() - started
    tokens = n_input_tokens(items)
    return {
        **online_metrics(items, values),
        "n_rollouts": len(items), "n_prompts": len({it["prompt_id"] for it in items}),
        "n_tokens": sum(len(it["completion_token_ids"]) for it in items), "n_input_tokens": tokens,
        "reward_mean": float(np.mean([it["reward"] for it in items])) if items else None,
        "n_minibatches": len(groups), "n_optimizer_steps": len(grad_norms), "n_micro_batches": n_micro,
        "grad_norm_preclip": grad_norms, "clipped": sum(g > grad_clip for g in grad_norms),
        "lr": lrs, "lr_head": lr_head, "micro_batch_tokens": budget.tokens, "oom_halvings": budget.halvings,
        "seconds": round(seconds, 3), "tokens_per_s": round(tokens / seconds, 1) if seconds > 0 else None,
    }


def make_optimizer(cfg: Mapping, value_model: ValueModel, lr: float):
    """AdamW on adapter "v" (lr) and the head (head_lr_mult x lr); warmup_steps linear warmup, then constant."""
    cc = cfg["critic"]
    optimizer = torch.optim.AdamW(
        [{"params": value_model.adapter_parameters(), "lr": lr},
         {"params": value_model.head_parameters(), "lr": lr * cc["head_lr_mult"]}],
        lr=lr, betas=tuple(cc["betas"]), eps=cc["eps"], weight_decay=cc["weight_decay"])
    warmup = cc["warmup_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: train_opsd.warmup_factor(epoch, warmup))
    return optimizer, scheduler


def build_value_model(cfg: Mapping, seed: int) -> ValueModel:
    cc = cfg["critic"]
    base = scoring.load_model(cfg, chplatform.device())
    return ValueModel.create(base, train_opsd.lora_config(cfg), seed=seed, head_bias=cc["head_init_bias"],
                             gradient_checkpointing=cc["gradient_checkpointing"])


def check_fresh_critic(value_model: ValueModel, items: Sequence[Mapping], head_bias: float) -> None:
    """Start-up checks on the real model: only adapter "v" trains, fp32 weights, and V == the head bias exactly."""
    trainable = {id(p) for p in value_model.model.parameters() if p.requires_grad}
    if trainable != {id(p) for p in value_model.adapter_parameters()}:
        raise RuntimeError("expected exactly adapter 'v' to be trainable in the base model")
    if any(p.dtype != torch.float32 for p in value_model.parameters()):
        raise RuntimeError("adapter 'v' and the value head must be fp32")
    sub = [items[i] for i in micro_batches(items, 4096)[0]]
    V, mask = value_model.values([it["student_prompt_ids"] for it in sub], [it["completion_token_ids"] for it in sub])
    expected = torch.tensor(float(head_bias), dtype=V.dtype, device=V.device)
    if not bool((V[mask] == expected).all()):
        raise RuntimeError(f"a fresh critic must give V = {head_bias} everywhere; got {V[mask].min()}..{V[mask].max()}")
    logger.info("start-up checks passed: adapter 'v' + head fp32 and trainable, base frozen, V = %s everywhere",
                head_bias)


def check_adapter_learns(value_model: ValueModel) -> None:
    """After the first rollout step: LoRA B of "v" must have moved from 0 (the gradient reaches the adapter)."""
    moved = any(bool(p.detach().ne(0).any()) for key, p in value_model._state.items() if ".lora_B" in key)
    if not moved:
        raise RuntimeError("adapter 'v' did not move in the first rollout step: no gradient reaches the LoRA "
                           "weights (only the head is training)")


# ---------------------------------------------------------------------------------------------- held-out


def heldout_schema():
    import pyarrow as pa

    skip = {"student_logprob_sampled", "teacher_logprob_sampled", "D"}  # no trainer or teacher pass here
    return pa.schema([f for f in train_opsd.rollout_schema() if f.name not in skip])


def heldout_manifest(cfg: Mapping, plan: Plan, trunk: Mapping, records: Sequence[Mapping]) -> dict:
    """What heldout_pK.parquet depends on. generate_heldout stores it in heldout_pK.json; heldout_ready compares."""
    s = cfg["sampling"]
    heldout = runmeta.read_json(resolve_path(cfg["critic"]["heldout_file"])) or {}
    ids = [r["id"] for r in records]
    return {
        "adapter_sha256": rollout.adapter_sha256(plan.adapter_dir),
        "model": {"name": cfg["model"]["name"], "revision": cfg["model"]["revision"]},  # the tokenizer's revision too
        "prompt_version": prompts.PROMPT_VERSION, "prompt_fingerprint": prompts.prompt_fingerprint(),
        "sampling": {"temperature": s["temperature"], "top_p": s["top_p"], "max_new_tokens": s["max_new_tokens"],
                     "enable_thinking": cfg["model"]["enable_thinking"]},
        "seed_inputs": {"trunk_seed": trunk["seed"], "k": plan.k},  # heldout_seed(trunk seed, K, prompt id)
        "grader_id": grading.grader_id(), "grading_timeout_s": cfg["grading"]["timeout_s"],
        "heldout_revisions": heldout.get("revisions"),
        "critic_heldout_ids_sha256": hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest(),
        "n_prompts": len(ids), "n_samples": plan.heldout_samples,
    }


def changed_fields(saved: Mapping, now: Mapping, prefix: str = "") -> list[str]:
    """'key: saved X, now Y' for every dotted key whose value differs between two manifests (or is on one side
    only). ``now`` goes through JSON first, as the saved side did."""
    now = json.loads(json.dumps(now, default=str))
    out = []
    for key in sorted(set(saved) | set(now), key=str):
        a, b = saved.get(key, _MISSING), now.get(key, _MISSING)
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            out += changed_fields(a, b, f"{prefix}{key}.")
        elif a != b:
            shown = ["nothing" if x is _MISSING else repr(x) for x in (a, b)]
            out.append(f"{prefix}{key}: saved {shown[0]}, now {shown[1]}")
    return out


def heldout_row_problems(rows: Sequence[Mapping], expected_ids: Sequence[str], n_samples: int,
                         critic_heldout_ids: set[str], adapter_sha: str) -> list[str]:
    """Why heldout_pK.parquet's rows are not exactly sample_idx 0..n_samples-1, once each, of every expected prompt
    (no other prompts, all of them critic_heldout prompts, all sampled with the fork adapter)."""
    by_prompt: dict[str, list] = defaultdict(list)
    for row in rows:
        by_prompt[row["prompt_id"]].append(row["sample_idx"])
    problems = []
    outside = sorted(set(by_prompt) - set(critic_heldout_ids))
    if outside:
        problems.append(f"{len(outside)} prompts that are not critic_heldout prompts: {outside[:5]}")
    extra = sorted(set(by_prompt) - set(expected_ids) - set(outside))
    if extra:
        problems.append(f"{len(extra)} prompts this run does not use: {extra[:5]}")
    missing = [pid for pid in expected_ids if pid not in by_prompt]
    if missing:
        problems.append(f"{len(missing)} prompts missing: {missing[:5]}")
    want = set(range(n_samples))
    bad = []
    for pid in expected_ids:
        if pid in by_prompt:
            counts = Counter(by_prompt[pid])
            dup = sorted((i for i, c in counts.items() if c > 1), key=str)
            lost, stray = sorted(want - set(counts)), sorted(set(counts) - want, key=str)
            if dup or lost or stray:
                bad.append(f"{pid} (duplicated {dup}, missing {lost}, out of range {stray})")
    if bad:
        problems.append(f"{len(bad)} prompts without exactly sample_idx 0..{n_samples - 1}: {'; '.join(bad[:5])}")
    adapters = {row.get("adapter_id") for row in rows}
    if rows and adapters != {adapter_sha}:
        problems.append(f"rows sampled with adapters {sorted(map(str, adapters))[:3]}, expected {adapter_sha}")
    return problems


def heldout_ready(cfg: Mapping, plan: Plan, trunk: Mapping, records: Sequence[Mapping]) -> bool:
    """heldout_pK.parquet can be reused: the manifest in heldout_pK.json equals heldout_manifest() and the rows pass
    heldout_row_problems. Otherwise logs what changed and returns False: the caller regenerates it (~5 min)."""
    import pyarrow.parquet as pq

    if not plan.heldout_path.is_file() or not (plan.adapter_dir / checkpoint.ADAPTER_WEIGHTS).is_file():
        return False
    sidecar = runmeta.read_json(plan.heldout_path.with_suffix(".json")) or {}
    expected = heldout_manifest(cfg, plan, trunk, records)
    changed = changed_fields(sidecar.get("manifest") or {}, expected)
    if changed:
        logger.warning("%s: regenerating, these changed since it was made: %s", plan.heldout_path, "; ".join(changed))
        return False
    rows = pq.read_table(plan.heldout_path, columns=["prompt_id", "sample_idx", "adapter_id"]).to_pylist()
    problems = heldout_row_problems(rows, [r["id"] for r in records], plan.heldout_samples,
                                    {r["id"] for r in heldout_records(cfg)}, expected["adapter_sha256"])
    if problems:
        logger.warning("%s: regenerating, its rows are wrong: %s", plan.heldout_path, "; ".join(problems))
        return False
    return True


def generate_heldout(cfg: Mapping, plan: Plan, trunk: Mapping, records: Sequence[Mapping]) -> dict:
    """Child-process stage: sample heldout_samples completions per held-out prompt from the fork adapter (student
    prompt, cfg sampling: T 1.0, top_p 1.0, 2048 tokens, thinking off), grade them, write heldout_pK.parquet."""
    started = time.perf_counter()
    pool, _ = data.load_train_pool(cfg)
    fingerprints = {"train_pool": data.fingerprint_entry(pool, data.ids_key(pool))}
    checked = data.check_pool_fingerprints(fingerprints, data.committed_pool_fingerprints(),
                                           revisions=dataset_revisions(cfg))
    by_id = {ex["id"]: ex for ex in pool}
    missing = [r["id"] for r in records if r["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} critic_heldout ids are not in the pinned train pool: {missing[:5]}")
    examples = [by_id[r["id"]] for r in records]
    adapter_id = rollout.adapter_sha256(plan.adapter_dir)
    with grading.GradingPool(cfg) as grader:
        llm = rollout.make_llm(cfg, enable_lora=True)
        tok = llm.get_tokenizer()
        s_ids = [prompts.encode(prompts.student_messages(ex["question"]), tok) for ex in examples]
        prompts.check_thinking_off(tok.decode(s_ids[0]))
        rollout.check_prompts_fit(s_ids, [ex["id"] for ex in examples], cfg["sampling"]["max_new_tokens"],
                                  cfg["engine"]["max_model_len"])
        seeds = [heldout_seed(trunk["seed"], plan.k, ex["id"]) for ex in examples]
        outs = rollout.sample(llm, s_ids, cfg, n=plan.heldout_samples, seed=seeds, lora_path=plan.adapter_dir,
                              return_logprobs=True)
        rewards, statuses = train_opsd.grade_rollouts(grader, outs, examples)
        counts = grader.counts()
    rows = []
    for i, (ex, samples) in enumerate(zip(examples, outs)):
        for j, sample in enumerate(samples):
            rows.append({
                "arm": trunk.get("arm"), "seed": trunk["seed"], "step": plan.k, "prompt_id": ex["id"],
                "sample_idx": j, "source": ex["source"], "level": ex["level"], "rollout_seed": seeds[i],
                "student_prompt_ids": s_ids[i], "completion_token_ids": list(sample["token_ids"]),
                "completion_len": len(sample["token_ids"]), "finish_reason": sample["finish_reason"],
                "truncated": sample["finish_reason"] == "length", "reward": rewards[i][j],
                "grade_status": statuses[i][j], "text": sample["text"],
                "temperature": cfg["sampling"]["temperature"], "sampler_logprobs": list(sample["logprobs"]),
                "adapter_id": adapter_id,
            })
    train_opsd._write_parquet(rows, heldout_schema(), plan.heldout_path)
    p_hat = {ex["id"]: float(np.mean(r)) for ex, r in zip(examples, rewards)}
    summary = {"run": plan.run, "k": plan.k, "adapter": train_opsd._rel(plan.adapter_dir), "adapter_id": adapter_id,
               "n_prompts": len(examples), "n_samples": plan.heldout_samples, "p_hat_k_mean": float(np.mean(list(
                   p_hat.values()))), "truncation_rate": float(np.mean([r["truncated"] for r in rows])),
               "grading": counts, "generation": outs.stats, "wall_seconds": round(time.perf_counter() - started, 1),
               "created_at": runmeta.now_iso(), "manifest": heldout_manifest(cfg, plan, trunk, records),
               "pool_fingerprints_v2": fingerprints, "pool_fingerprints_v2_checked": checked, "p_hat_k": p_hat}
    runmeta.atomic_write_json(plan.heldout_path.with_suffix(".json"), summary)
    logger.info("held-out targets: %d prompts x %d samples from %s, mean p_hat_K %.3f (truncation %.3f) -> %s",
                len(examples), plan.heldout_samples, plan.adapter_dir, summary["p_hat_k_mean"],
                summary["truncation_rate"], plan.heldout_path)
    return summary


def load_heldout(plan: Plan, records: Sequence[Mapping]) -> dict:
    """The held-out rollouts (items), and per prompt: student prompt ids, p_hat_K and the Phase 0 base p_hat."""
    import pyarrow.parquet as pq

    rows = pq.read_table(plan.heldout_path).to_pylist()
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_prompt[row["prompt_id"]].append(row)
    ids = [r["id"] for r in records]
    items = [{"prompt_id": row["prompt_id"], "student_prompt_ids": list(row["student_prompt_ids"]),
              "completion_token_ids": list(row["completion_token_ids"]), "reward": int(row["reward"]), "r": None}
             for pid in ids for row in by_prompt[pid]]
    return {
        "ids": ids, "items": items,
        "prompt_ids": [list(by_prompt[pid][0]["student_prompt_ids"]) for pid in ids],
        "p_hat_k": np.array([np.mean([row["reward"] for row in by_prompt[pid]]) for pid in ids], dtype=np.float64),
        "p_hat_base": np.array([float(r["p_hat"]) if r.get("p_hat") is not None else np.nan for r in records]),
        "sources": [r.get("source") for r in records], "levels": [r.get("level") for r in records],
        "n_samples": plan.heldout_samples,
    }


# ------------------------------------------------------------------------------------------------ Hub


class CriticHub(train_opsd.Hub):
    """hub_sync.py pulls and pushes (subprocesses, as Phase A). A local dir <root>/<name>/... is <name>/... in the
    repo: runs/phaseA/van-s0 is phaseA/van-s0, runs/critic/van-s0 is critic/van-s0."""

    def __init__(self, repo: str | None):
        super().__init__(repo, Path("."), "")

    @staticmethod
    def repo_path(local: Path, root: Path) -> str:
        """runs/critic/van-s0/w0-49 -> critic/van-s0/w0-49 (relative to the parent of ``root``)."""
        return local.resolve().relative_to(root.resolve().parent).as_posix()

    def pull(self, local: Path, root: Path, include: Sequence[str]) -> None:
        if not self.repo or not include:
            return
        args = ["--path", self.repo_path(local, root), "--dest", str(root.resolve().parent)]
        for pattern in include:
            args += ["--include", pattern]
        logger.info("pulling %d paths from %s:%s", len(include), self.repo, self.repo_path(local, root))
        if self._call("pull", *args) != 0:
            raise RuntimeError(f"hub_sync pull from {self.repo} failed (see above)")

    def upload(self, local: Path, root: Path, message: str, exclude: Sequence[str] = (),
               delete: Sequence[str] = ()) -> float:
        if not self.repo:
            return 0.0
        args = ["--path", str(local), "--path_in_repo", self.repo_path(local, root), "--message", message]
        for pattern in (*LOCAL_ONLY, *exclude):
            args += ["--exclude", pattern]
        for pattern in delete:
            args += ["--delete", pattern]
        started = time.perf_counter()
        if self._call("push", *args) != 0:
            logger.warning("hub push failed; the outputs are still on local disk in %s", local)
        return time.perf_counter() - started


def trunk_missing(plan: Plan) -> list[str]:
    """Trunk files this plan needs that are not on local disk (globs relative to the trunk dir)."""
    rollouts = [f"{train_opsd.ROLLOUTS_DIR}/{train_opsd.step_name(s)}.parquet"
                for s in range(plan.window[0], plan.window[1] + 1)]
    out = [rel for rel in rollouts if not (plan.trunk_dir / rel).is_file()]
    if not all((plan.adapter_dir / f).is_file() for f in (checkpoint.ADAPTER_WEIGHTS, "adapter_config.json")):
        out.append(f"{train_opsd.ADAPTERS_DIR}/{train_opsd.step_name(plan.k)}/**")
    out += [name for name in (train_opsd.METRICS, runmeta.RUN_META) if not (plan.trunk_dir / name).is_file()]
    return out


def outputs_missing(plan: Plan) -> list[str]:
    """This critic's outputs that a disconnected run, or a finished one on another machine, left on the Hub only
    (globs relative to <out_root>/<run>): the held-out targets, each LR's files, and the window's selection.json,
    critic_eval.json and critic_eval_prompts.parquet."""
    out = [p.name for p in (plan.heldout_path, plan.heldout_path.with_suffix(".json")) if not p.is_file()]
    window_rel = plan.window_dir.name
    for lr in plan.lrs:
        rel = f"{window_rel}/{lr_name(lr)}"
        if not (plan.lr_dir(lr) / METRICS).is_file():
            out += [f"{rel}/{METRICS}", f"{rel}/{EVALS}", f"{rel}/{MANIFEST}", f"{rel}/{RESUME}/**",
                    f"{rel}/{CHECKPOINTS}/{train_opsd.step_name(plan.final_step)}/**"]
    out += [f"{window_rel}/{name}" for name in (SELECTION, CRITIC_EVAL, CRITIC_EVAL_PROMPTS)
            if not (plan.window_dir / name).is_file()]
    return out


def pull_outputs(plan: Plan, hub: CriticHub) -> None:
    """This critic's outputs missing locally (outputs_missing), from the Hub; a smoke run pulls none."""
    if not plan.smoke:
        hub.pull(plan.out_dir, plan.out_dir.parent, outputs_missing(plan))


def pull_trunk(plan: Plan, hub: CriticHub) -> None:
    """The trunk files this plan needs (trunk_missing), from the Hub; refuses if any but metrics.jsonl and
    run_meta.json is still missing."""
    hub.pull(plan.trunk_dir, plan.trunk_dir.parent, trunk_missing(plan))
    still = [p for p in trunk_missing(plan) if p not in (train_opsd.METRICS, runmeta.RUN_META)]
    if still:
        raise FileNotFoundError(f"{plan.trunk_dir} lacks {still[:5]}{' ...' if len(still) > 5 else ''}"
                                f"{'' if hub.repo else ' (pass --hf_repo to pull them)'}")


# ----------------------------------------------------------------------------------------------- replay


def lr_final_row(plan: Plan, lr: float) -> dict | None:
    """A finished LR's final evals row: the row of its last checkpoint, written with that checkpoint's value head.
    None if the LR is not finished."""
    lr_dir = plan.lr_dir(lr)
    done = [r for r in train_opsd.read_rows(lr_dir / EVALS) if r.get("step") == plan.final_step]
    final_ckpt = lr_dir / CHECKPOINTS / train_opsd.step_name(plan.final_step)
    return done[-1] if done and (final_ckpt / HEAD_WEIGHTS).is_file() else None


def reset_lr_dir(lr_dir: Path, window_lo: int, next_step: int) -> None:
    """Drop the outputs a (re)start redoes: metrics rows of rollout steps >= next_step, evals rows and checkpoints
    after next_step (a fresh start, next_step == window lo, drops everything). Interrupted checkpoint swaps are
    repaired first (checkpoint.recover)."""
    train_opsd.keep_rows(lr_dir / METRICS, lambda r: r.get("rollout_step", -1) < next_step)
    train_opsd.keep_rows(lr_dir / EVALS, lambda r: next_step > window_lo and r.get("step", -1) <= next_step)
    ckpts = lr_dir / CHECKPOINTS
    indices = {int(m.group(1)) for p in ckpts.glob("step_*") if (m := train_opsd._INDEXED_RE.fullmatch(p.name))}
    for n in sorted(indices):
        path = ckpts / train_opsd.step_name(n)
        checkpoint.recover(path)
        if n > next_step and path.exists():
            shutil.rmtree(path)


@dataclass
class Replay:
    """Everything a replay over the window needs, shared by the LRs."""

    cfg: Mapping
    plan: Plan
    trunk: dict
    chash: str
    steps: dict[int, tuple[list[dict], list[dict]]]  # rollout step -> (training, validation) items
    heldout: dict
    hub: CriticHub
    budget: TokenBudget
    identity: dict  # run_identity(): every LR's manifest.json holds it, with the LR
    full_grid_tokens: float | None = None  # smoke: projected training tokens of one full-window LR
    timings: dict = field(default_factory=dict)
    env: dict = field(default_factory=dict)  # this session's runmeta.session_env(), recorded per LR session
    allow_env_change: bool = False  # --allow_env_change: resume an LR in another environment than its first session

    @property
    def cc(self) -> Mapping:
        return self.cfg["critic"]

    def write_manifest(self, lr: float, lr_dir: Path) -> None:
        git = runmeta.git_info()
        runmeta.atomic_write_json(lr_dir / MANIFEST, {
            "identity": {**self.identity, "lr": lr},
            "code": {"commit": git.get("commit"), "dirty": git.get("dirty"), "later_commits": []},
            "resume_history": [self.session(lr_dir, self.plan.window[0], git, [])],
            "created_at": runmeta.now_iso()})

    def session(self, lr_dir: Path, start: int, git: Mapping, env_changes: Sequence[str]) -> dict:
        """One entry of an LR's resume_history (manifest.json): where it (re)started, the checkout and the env."""
        return {"start_step": start, "commit": git.get("commit"), "dirty": git.get("dirty"),
                "started_at": runmeta.now_iso(), "env": self.env, "allow_env_change": self.allow_env_change,
                "env_changes": list(env_changes)}

    def check_env(self, lr: float, lr_dir: Path, start: int) -> None:
        """Before resuming an LR: this session's environment must be its first session's (runmeta.check_session_env),
        unless --allow_env_change; the session is appended to the manifest's resume_history either way."""
        saved = runmeta.read_json(lr_dir / MANIFEST) or {}
        history = list(saved.get("resume_history") or [])
        try:
            changes = runmeta.check_session_env(history, self.env, allow=self.allow_env_change,
                                                where=f"{lr_name(lr)} ({lr_dir})")
        except runmeta.EnvChangeError as exc:
            raise ResumeError(str(exc)) from None
        runmeta.atomic_write_json(lr_dir / MANIFEST, {**saved, "resume_history": [
            *history, self.session(lr_dir, start, runmeta.git_info(), changes)], "updated_at": runmeta.now_iso()})

    def check_manifest(self, lr: float, lr_dir: Path) -> None:
        """Before a finished LR is reused or a stopped one resumed: its manifest.json must hold this run's identity
        (run_identity + lr), it must have started from a clean tree, the tree must be clean now, and none of
        CRITIC_CODE may differ between the commit it started at and HEAD. A later commit without such changes is
        allowed, logged and added to the manifest. Raises ResumeError otherwise."""
        saved = runmeta.read_json(lr_dir / MANIFEST)
        if not (isinstance(saved, Mapping) and isinstance(saved.get("identity"), Mapping)):
            raise ResumeError(f"{lr_dir} holds finished or resumable outputs but no {MANIFEST}: nothing records which "
                              f"config, trunk, data and held-out targets made them. Delete {lr_dir} to redo this LR.")
        diffs = changed_fields(saved["identity"], {**self.identity, "lr": lr})
        if diffs:
            raise ResumeError(f"{lr_dir} was made from other inputs or settings: {'; '.join(diffs)}. Delete {lr_dir} "
                              "to redo this LR, or change them back.")
        code = dict(saved.get("code") or {})
        if code.get("dirty"):
            raise ResumeError(f"{lr_dir} started with uncommitted changes; delete {lr_dir} to redo it (no commit "
                              "records the code that made it).")
        git = runmeta.git_info()
        if git.get("dirty"):
            raise ResumeError(f"the git tree has uncommitted changes, and {lr_dir} is reused or resumed only from a "
                              f"clean tree: commit or stash them (or delete {lr_dir} to redo this LR).")
        recorded, now = code.get("commit"), git.get("commit")
        if not (recorded and now):
            logger.warning("%s: cannot compare the critic code (commit recorded: %s, this checkout: %s)", lr_dir,
                           recorded, now)
            return
        if recorded == now:
            return
        changed = runmeta.git_changed_files(recorded, CRITIC_CODE)
        if changed is None:
            raise ResumeError(f"{lr_dir} was started at commit {recorded}, which git cannot compare with this "
                              f"checkout. Fetch that commit, or delete {lr_dir} to redo this LR.")
        if changed:
            raise ResumeError(f"the critic code changed since {lr_dir} was started at commit {recorded[:12]}: "
                              f"{', '.join(changed)}. Delete {lr_dir} to redo this LR with this code, or check out "
                              f"{recorded[:12]}.")
        logger.warning("%s was started at commit %s; continuing at %s, which changes none of %s", lr_dir, recorded[:12],
                       now[:12], ", ".join(Path(p).name for p in CRITIC_CODE))
        if now not in code.get("later_commits", []):
            code["later_commits"] = [*code.get("later_commits", []), now]
            runmeta.atomic_write_json(lr_dir / MANIFEST, {**saved, "code": code, "updated_at": runmeta.now_iso()})

    @property
    def val_items(self) -> list[dict]:
        return [it for s in sorted(self.steps) for it in self.steps[s][1]]

    def resume_meta(self, lr: float, next_step: int) -> dict:
        return {"next_step": next_step, "run": self.plan.run, "window": list(self.plan.window), "lr": lr,
                "trunk_seed": self.trunk["seed"], "config_hash": self.chash, "saved_at": runmeta.now_iso()}

    def check_resume(self, meta: Mapping, lr: float, lr_dir: Path) -> None:
        expected = {"run": self.plan.run, "window": list(self.plan.window), "lr": lr, "trunk_seed": self.trunk["seed"],
                    "config_hash": self.chash}
        diffs = [f"{k}: saved {meta.get(k)!r}, now {v!r}" for k, v in expected.items() if meta.get(k) != v]
        if diffs:
            raise ResumeError(f"refusing to resume from {lr_dir / RESUME}: {'; '.join(diffs)}. Delete that directory "
                              "to start this LR over, or change the settings back.")

    def evaluate(self, vm: ValueModel, step: int) -> dict:
        """Validation token MSE/EV (all of the window's validation rollouts) and held-out EV of V(s_0) against
        p_hat_K and the Phase 0 base p_hat (200 prompt-only forward passes)."""
        started = time.perf_counter()
        val = self.val_items
        values = predict(vm, val, self.budget)
        R = np.concatenate([np.full(len(v), float(it["reward"])) for it, v in zip(val, values)])
        V = np.concatenate([np.asarray(v, dtype=np.float64) for v in values])
        v0 = predict_states(vm, self.heldout["prompt_ids"], self.budget)
        base = self.heldout["p_hat_base"]
        has_base = ~np.isnan(base)
        report = v0_report(self.heldout["p_hat_k"], v0, self.heldout["sources"], self.heldout["levels"])
        macro = stats.rollout_mse_macro([it["reward"] for it in val], values)
        row = {"step": step, "val_token_mse": stats.mse(R, V), "val_token_ev": stats.explained_variance(R, V),
               "val_rollout_mse_macro": macro["mse"], "val_n_rollouts_empty": macro["n_empty"],
               "val_ev_v0": ev_v0(val, values), "val_token_by_reward": token_errors_by_reward(R, V),
               "val_n_rollouts": len(val), "val_n_tokens": int(R.size),
               "heldout_ev_pK": stats.explained_variance(self.heldout["p_hat_k"], v0),
               "heldout_mse_pK": stats.mse(self.heldout["p_hat_k"], v0),
               "heldout_ev_base": stats.explained_variance(base[has_base], v0[has_base]),
               "heldout_v0_mean": float(v0.mean()), **{f"heldout_v0_{k}_pK": v for k, v in report.items()},
               "heldout_n_prompts": len(v0), "checkpoint": f"{CHECKPOINTS}/{train_opsd.step_name(step)}",
               "seconds": round(time.perf_counter() - started, 2), "finished_at": runmeta.now_iso()}
        return row

    def project(self, rows: Sequence[Mapping], done_lrs: int) -> dict:
        """Projected seconds for the rest of this LR and of this grid (training at the measured rate; a no-grad
        evaluation pass at EVAL_SPEEDUP x that rate). Smoke runs also project the configured full grid."""
        rate = sum(r["n_input_tokens"] for r in rows) / max(sum(r["seconds"] for r in rows), 1e-9)
        lo, hi = self.plan.window
        last = rows[-1]["rollout_step"]
        every = self.cc["checkpoint_every"]
        ckpts = checkpoint_steps(self.plan.window, every)
        eval_s = n_input_tokens(self.val_items) / (EVAL_SPEEDUP * rate)
        this_lr = (sum(n_input_tokens(self.steps[s][0]) for s in range(last + 1, hi + 1)) / rate
                   + len([n for n in ckpts if n > last + 1]) * eval_s)
        per_lr = sum(n_input_tokens(self.steps[s][0]) for s in range(lo, hi + 1)) / rate + len(ckpts) * eval_s
        final_eval_s = n_input_tokens(self.heldout["items"]) / (EVAL_SPEEDUP * rate)
        out = {"tokens_per_s": rate, "this_lr_s": this_lr,
               "grid_s": this_lr + max(0, len(self.plan.lrs) - done_lrs - 1) * per_lr + final_eval_s}
        if self.full_grid_tokens:
            full_window = self.cc["window"]
            n_steps = full_window[1] - full_window[0] + 1
            full_eval_s = n_input_tokens(self.val_items) / max(1, len(self.steps)) * n_steps / (EVAL_SPEEDUP * rate)
            out["full_grid_s"] = len(self.cc["lrs"]) * (self.full_grid_tokens / rate
                                                        + len(checkpoint_steps(full_window, every)) * full_eval_s)
        return out

    def run_lr(self, lr: float, done_lrs: int) -> tuple[dict, ValueModel | None]:
        """Replay the window with one LR (or resume it); returns its final evals row and the live critic (None if
        the LR was already done)."""
        plan, cc = self.plan, self.cc
        lr_dir = plan.lr_dir(lr)
        lr_dir.mkdir(parents=True, exist_ok=True)
        final = plan.final_step
        done = lr_final_row(plan, lr)
        state = checkpoint.read_state_meta(lr_dir / RESUME)
        if done is not None or state is not None:
            self.check_manifest(lr, lr_dir)  # before anything in it is reused, selection included
        if done is not None:
            logger.info("%s: already done (final validation MSE %s)", lr_name(lr), _fmt(done["val_token_mse"]))
            return done, None
        started = time.perf_counter()
        vm = build_value_model(self.cfg, lr_seed(self.trunk["seed"], lr))
        optimizer, scheduler = make_optimizer(self.cfg, vm, lr)
        lo, hi = plan.window
        start = lo
        if state is not None:
            self.check_resume(state, lr, lr_dir)
            self.check_env(lr, lr_dir, int(state["next_step"]))
            checkpoint.load_state(lr_dir / RESUME, model=vm, optimizer=optimizer, scheduler=scheduler)
            start = int(state["next_step"])
            logger.info("%s: resumed from %s at rollout step %d", lr_name(lr), lr_dir / RESUME, start)
        elif (lr_dir / METRICS).exists():
            logger.warning("%s has outputs but no resume state: starting this LR over", lr_dir)
        reset_lr_dir(lr_dir, lo, start)
        if start == lo:
            self.write_manifest(lr, lr_dir)
            check_fresh_critic(vm, self.steps[lo][0], cc["head_init_bias"])
        rows: list[dict] = []
        ckpts = checkpoint_steps(plan.window, cc["checkpoint_every"])
        for s in range(start, hi + 1):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            m = train_on_items(vm, optimizer, scheduler, self.steps[s][0], grad_clip=cc["grad_clip"],
                               minibatches=cc["minibatches_per_step"], seed=shuffle_seed(self.trunk["seed"], s),
                               budget=self.budget)
            if s == lo:
                check_adapter_learns(vm)
            row = {"rollout_step": s, "lr_adapter": lr, **m, **train_opsd.gpu_memory(),
                   "finished_at": runmeta.now_iso()}
            data.append_jsonl(lr_dir / METRICS, [row])
            rows.append(row)
            clipped = f" ({row['clipped']} clipped)" if row["clipped"] else ""
            logger.info("%s step %d/%d: pre-update MSE %s EV %s EV(V0) %s H5 rho td %s adv %s | grad %.3f%s | "
                        "%d tokens %.1fs (%.0f tok/s, %d micro-batches)", lr_name(lr), s, hi,
                        _fmt(row[ONLINE + "token_mse"]), _fmt(row[ONLINE + "token_ev"]), _fmt(row[ONLINE + "ev_v0"]),
                        _fmt(row[ONLINE + "td_spearman_pooled"]), _fmt(row[ONLINE + "adv_spearman_pooled"]),
                        max(row["grad_norm_preclip"] or [0.0]), clipped, row["n_input_tokens"], row["seconds"],
                        row["tokens_per_s"] or 0.0, row["n_micro_batches"])
            if len(rows) == 2:
                p = self.project(rows, done_lrs)
                self.timings.setdefault("projections", []).append({"lr": lr, **p})
                msg = (f"timing: {p['tokens_per_s']:,.0f} tokens/s (prompt + completion, forward + backward). "
                       f"Projected: this LR {p['this_lr_s'] / 60:.1f} min more, this grid {p['grid_s'] / 60:.1f} min")
                if "full_grid_s" in p:
                    msg += (f"; the full grid ({len(cc['lrs'])} LRs, window {cc['window'][0]}-{cc['window'][1]}): "
                            f"{p['full_grid_s'] / 60:.0f} min of training + evals")
                logger.info("%s", msg)
                print(msg, flush=True)
            n = s + 1
            if n in ckpts:
                checkpoint.write_dir_atomic(lr_dir / CHECKPOINTS / train_opsd.step_name(n), vm.save)
                ev = self.evaluate(vm, n)
                data.append_jsonl(lr_dir / EVALS, [ev])
                logger.info("%s checkpoint %d: validation MSE %.5f EV %s | held-out EV(V0) vs p_hat_K %s, vs base "
                            "p_hat %s", lr_name(lr), n, ev["val_token_mse"], _fmt(ev["val_token_ev"]),
                            _fmt(ev["heldout_ev_pK"]), _fmt(ev["heldout_ev_base"]))
                checkpoint.save_state(lr_dir / RESUME, model=vm, optimizer=optimizer, scheduler=scheduler,
                                      meta=self.resume_meta(lr, n))
                if not plan.smoke:
                    self.hub.upload(lr_dir, plan.out_dir.parent, f"critic {plan.run} {plan.window_dir.name} "
                                    f"{lr_name(lr)} step {n}")
        self.timings.setdefault("lrs", {})[lr_name(lr)] = {"wall_seconds": round(time.perf_counter() - started, 1),
                                                           "start_step": start}
        last = [r for r in train_opsd.read_rows(lr_dir / EVALS) if r.get("step") == final]
        return last[-1], vm


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


# -------------------------------------------------------------------------- selection, evaluation, decision


def select_lr(final_mse: Mapping[float, float | None], tolerance: float) -> dict:
    """Pre-registered: the lowest final validation token MSE; every LR within ``tolerance`` (relative) of it
    qualifies and the smallest of those wins. The held-out prompts play no part."""
    valid = {float(lr): float(m) for lr, m in final_mse.items() if m is not None and math.isfinite(m)}
    if not valid:
        raise ValueError(f"no LR has a finite final validation MSE: {dict(final_mse)}")
    best_lr = min(valid, key=lambda lr: (valid[lr], lr))
    best = valid[best_lr]
    candidates = sorted(lr for lr, m in valid.items() if m <= best * (1.0 + tolerance))
    return {"selected_lr": candidates[0], "lowest_mse_lr": best_lr, "lowest_mse": best, "within_tolerance": candidates,
            "tolerance": tolerance, "final_val_token_mse": {lr_name(lr): m for lr, m in sorted(valid.items())},
            "rule": "lowest final validation token MSE; if several are within the tolerance of it, the smallest LR"}


def v0_report(p_hat, v0, sources: Sequence, levels: Sequence) -> dict:
    """Report-only numbers for V(s_0) against p_hat over held-out prompts (no gate, no thresholds): bias = mean
    V(s_0) - mean p_hat, MAE, the OLS line p_hat = ols_intercept + ols_slope * V(s_0), and EV/MSE per source and
    per MATH level (critic_heldout's source and level; GSM8K prompts have no level)."""
    p, v = np.asarray(p_hat, dtype=np.float64), np.asarray(v0, dtype=np.float64)
    slope, intercept = stats.ols(v, p)

    def group(selected) -> dict:
        sel = np.asarray(selected, dtype=bool)
        return {"n_prompts": int(sel.sum()), "ev": stats.explained_variance(p[sel], v[sel]),
                "mse": stats.mse(p[sel], v[sel])}

    return {"bias": float(v.mean() - p.mean()) if v.size else None, "mae": stats.mae(p, v), "ols_slope": slope,
            "ols_intercept": intercept,
            "by_source": {s: group([x == s for x in sources]) for s in sorted({x for x in sources if x is not None})},
            "by_level": {str(lv): group([x == lv for x in levels])
                         for lv in sorted({x for x in levels if x is not None})}}


def token_errors_by_reward(R, V) -> dict:
    """Report-only: token-level MSE and MAE of V(s_t) against R, separately over rollouts with R = 0 and R = 1."""
    R, V = np.asarray(R, dtype=np.float64), np.asarray(V, dtype=np.float64)
    return {f"R={r}": {"n_tokens": int((R == r).sum()), "mse": stats.mse(R[R == r], V[R == r]),
                       "mae": stats.mae(R[R == r], V[R == r])} for r in (0, 1)}


def final_evaluation(replay: Replay, vm: ValueModel) -> tuple[dict, list[dict]]:
    """critic_eval.json's numbers for one critic on the held-out rollouts (heldout_pK), and its per-prompt rows
    (critic_eval_prompts.parquet: every report-only statistic can be recomputed from them). The bootstrap CIs, the
    macro MSE and the rows are report-only: neither selection nor the decision reads them."""
    cc, h = replay.cc, replay.heldout
    v0 = predict_states(vm, h["prompt_ids"], replay.budget)
    p_k, base = h["p_hat_k"], h["p_hat_base"]
    has_base = ~np.isnan(base)
    ev = stats.explained_variance(p_k, v0)
    ceiling = stats.binomial_noise_ceiling(p_k, h["n_samples"])
    values = predict(vm, h["items"], replay.budget)
    R = np.concatenate([np.full(len(v), float(it["reward"])) for it, v in zip(h["items"], values)])
    V = np.concatenate([np.asarray(v, dtype=np.float64) for v in values])
    t = np.concatenate([np.arange(len(v)) for v in values])
    T = np.concatenate([np.full(len(v), len(v)) for v in values])
    abs_idx, abs_labels = stats.position_bins(t, cc["position_bins"])
    rel_idx, rel_labels = stats.relative_bins(t, T, cc["relative_bins"])
    boot = (cc["bootstrap_replicates"], cc["bootstrap_seed"])
    macro = stats.rollout_mse_macro([it["reward"] for it in h["items"]], values)
    report = {
        "EV_heldout": ev, "noise_ceiling": ceiling,
        "ev_over_ceiling": ev / ceiling if ev is not None and ceiling else None,
        "EV_heldout_bootstrap": stats.bootstrap_ci(stats.explained_variance_rows, (p_k, v0), *boot),
        "ev_vs_base_p_hat": stats.explained_variance(base[has_base], v0[has_base]),
        "mse_vs_p_hat_k": stats.mse(p_k, v0),
        "mse_vs_p_hat_k_bootstrap": stats.bootstrap_ci(stats.mse_rows, (p_k, v0), *boot),
        "v0_mean": float(v0.mean()), "p_hat_k_mean": float(p_k.mean()),
        "n_prompts": len(v0), "n_samples": h["n_samples"], "n_rollouts": len(h["items"]),
        "token_ev_vs_R": stats.explained_variance(R, V), "token_mse_vs_R": stats.mse(R, V), "n_tokens": int(R.size),
        "heldout_rollout_mse_macro": macro["mse"], "heldout_n_rollouts_empty": macro["n_empty"],
        "ev_by_position": {"absolute": stats.ev_by_bin(abs_idx, abs_labels, R, V),
                           "relative": stats.ev_by_bin(rel_idx, rel_labels, R, V)},
        "calibration": stats.calibration(v0, p_k, cc["calibration_bins"]),
        **{f"heldout_v0_{k}_pK": v for k, v in v0_report(p_k, v0, h["sources"], h["levels"]).items()},
        "heldout_token_by_reward": token_errors_by_reward(R, V),
    }
    rows = [{"prompt_id": pid, "source": src, "level": lv, "p_hat_k": float(pk),
             "p_hat_base": None if np.isnan(pb) else float(pb), "v0": float(v)}
            for pid, src, lv, pk, pb, v in zip(h["ids"], h["sources"], h["levels"], p_k, base, v0)]
    return report, rows


def prompt_rows_schema():
    import pyarrow as pa

    return pa.schema([("prompt_id", pa.string()), ("source", pa.string()), ("level", pa.int64()),
                      ("p_hat_k", pa.float64()), ("p_hat_base", pa.float64()), ("v0", pa.float64())])


def decide(ev: float | None, *, run: str, k: int, window: tuple[int, int], lr: float, cc: Mapping,
           hf_repo: str | None = None, smoke: bool = False) -> dict:
    """The pre-registered decision for EV_heldout on rung (K, window) of critic.ladder, and the exact next command.

    EV >= gate_ev: PASS, fork at K with this critic. Below it: the next rung (a fresh critic, same LR). Below it on
    the last rung: Phase B runs at that K anyway, and EV < bottleneck_ev reports the critic as the bottleneck.
    """
    gate, floor = cc["gate_ev"], cc["bottleneck_ev"]
    ladder = [(int(r["fork_step"]), tuple(int(x) for x in r["window"])) for r in cc["ladder"]]
    rung = ladder.index((k, tuple(window))) if (k, tuple(window)) in ladder else None
    passed = ev is not None and ev >= gate
    out = {"EV_heldout": ev, "gate_ev": gate, "bottleneck_ev": floor, "rung": rung, "k": k, "window": list(window),
           "lr": lr, "passed_gate": passed, "critic_bottleneck": False, "next_command": None}

    def command(next_k: int, next_window: tuple[int, int]) -> str:
        cmd = f"python scripts/train_critic.py --run {run} --window {next_window[0]}-{next_window[1]} --k {next_k} " \
              f"--lrs {lr:g}"
        return cmd + (f" --hf_repo {hf_repo}" if hf_repo else "")

    if smoke or rung is None:
        why = "smoke run" if smoke else f"K={k}, window {window[0]}-{window[1]} is not on the pre-registered ladder"
        out.update(decision="NO_DECISION", message=f"{why}: EV_heldout {_fmt(ev)} vs gate {gate} (no decision)")
        return out
    if passed:
        out.update(decision="PASS", message=f"PASS: EV_heldout {_fmt(ev)} >= {gate}. Fork Phase B at K={k} with this "
                                             f"critic (window {window[0]}-{window[1]}, lr {lr:g}).")
        return out
    if rung + 1 < len(ladder):
        nk, nw = ladder[rung + 1]
        out.update(decision="NEXT_RUNG", next_command=command(nk, nw),
                   message=f"EV_heldout {_fmt(ev)} < {gate}: next pre-registered step is a fresh critic with the same "
                           f"LR on window {nw[0]}-{nw[1]} at K={nk}, evaluated the same way.")
        return out
    bottleneck = ev is None or ev < floor
    out.update(decision="PHASE_B_ANYWAY", critic_bottleneck=bottleneck,
               message=f"EV_heldout {_fmt(ev)} < {gate} on the last rung: Phase B runs at K={k} anyway"
                       + (f"; EV < {floor}, so the critic is reported as the bottleneck." if bottleneck else "."))
    return out


# ------------------------------------------------------------------------------------------------ driver


def _child_heldout(plan: Plan, config_path: str, overrides: Sequence[str], allow_dirty: bool) -> None:
    """Run the held-out generation in a child process: vLLM's GPU memory is released when it exits."""
    cmd = [sys.executable, str(repo_root() / "scripts" / "train_critic.py"), "--stage", "heldout", "--config",
           config_path, *overrides, "--run", plan.run, "--k", str(plan.k), "--window",
           f"{plan.window[0]}-{plan.window[1]}"]
    if plan.smoke:
        cmd.append("--smoke")
    if allow_dirty:
        cmd.append("--allow_dirty")
    logger.info("held-out targets in a child process: %s", " ".join(cmd))
    code = subprocess.call(cmd)
    if code != 0:
        raise RuntimeError(f"the held-out generation child failed with exit code {code}")


def _heldout_subset(records: Sequence[Mapping], plan: Plan) -> list[dict]:
    return list(records[: plan.heldout_prompts] if plan.heldout_prompts else records)


def stage_heldout(cfg: Mapping, plan: Plan) -> int:
    trunk = trunk_identity(plan.trunk_dir, plan.run)
    records = _heldout_subset(heldout_records(cfg), plan)
    if heldout_ready(cfg, plan, trunk, records):
        logger.info("%s is up to date", plan.heldout_path)
        return 0
    meta = runmeta.collect(cfg, stage=f"critic_heldout_p{plan.k}", with_platform=False)
    meta.update(status="running", critic_heldout={"run": plan.run, "k": plan.k, "adapter": str(plan.adapter_dir)})
    runmeta.write_stage_meta(plan.out_dir, meta)
    summary = generate_heldout(cfg, plan, trunk, records)
    meta.update(status="done", finished_at=runmeta.now_iso(), platform=chplatform.platform_info(),
                summary={k: v for k, v in summary.items() if k != "p_hat_k"})
    runmeta.write_stage_meta(plan.out_dir, meta)
    return 0


def recorded_critic(plan: Plan) -> dict | None:
    """A finished critic's record: the window's critic_eval.json, if every LR of the plan is done (lr_final_row) and
    that file exists; else None. Read from files only, with no manifest check (Replay.check_manifest), since nothing
    is reused: a finished critic is never evaluated again, so its record (critic_eval_prompts.parquet: anchor 3's
    reference values for Phase B) stays as the machine that made it wrote it."""
    path = plan.window_dir / CRITIC_EVAL
    if not path.is_file() or any(lr_final_row(plan, lr) is None for lr in plan.lrs):
        return None
    return runmeta.read_json(path)


def log_recorded(plan: Plan, report: Mapping) -> None:
    """The recorded selection (selection.json, else critic_eval.json's copy of it) and decision of a finished critic."""
    selection = runmeta.read_json(plan.window_dir / SELECTION) or report.get("selection") or {}
    decision = report.get("decision") or {}
    window = report.get("window") or list(plan.window)
    selected = lr_name(selection["selected_lr"]) if selection.get("selected_lr") is not None else None
    logger.info("critic %s window %s-%s K=%s is finished (every LR of the plan done, %s written %s): nothing is "
                "evaluated, written or pushed. To redo its final evaluation, delete %s here and on the Hub.",
                report.get("run", plan.run), window[0], window[1], report.get("k", plan.k), CRITIC_EVAL,
                report.get("created_at", "(no date)"), plan.window_dir / CRITIC_EVAL)
    logger.info("recorded selection: %s (final validation MSE %s; rule: %s)", selected,
                _fmt((selection.get("final_val_token_mse") or {}).get(selected)), selection.get("rule"))
    logger.info("recorded decision: %s, EV_heldout %s (gate %s): %s", decision.get("decision"),
                _fmt(report.get("EV_heldout")), decision.get("gate_ev"), decision.get("message"))


def run_pipeline(cfg: Mapping, plan: Plan, *, config_path: str, overrides: Sequence[str], hf_repo: str | None,
                 allow_dirty: bool, allow_env_change: bool = False) -> dict:
    cc = cfg["critic"]
    wall = time.time()
    hub = CriticHub(hf_repo)
    if hf_repo and not plan.smoke:
        hub.check()
    elif not plan.smoke:
        logger.warning("no --hf_repo: outputs stay on this machine, and a disconnect cannot resume from the Hub")
    plan.window_dir.mkdir(parents=True, exist_ok=True)
    pull_outputs(plan, hub)
    recorded = recorded_critic(plan)
    if recorded is not None:  # before anything is written: run_meta.json, timing.json and the record stay as they are
        log_recorded(plan, recorded)
        return recorded
    pull_trunk(plan, hub)

    trunk = trunk_identity(plan.trunk_dir, plan.run)
    check_same_model_and_lora(cfg, trunk)
    records = _heldout_subset(heldout_records(cfg), plan)
    window = load_window(plan.trunk_dir, plan.window)
    check_no_heldout_leak(window, {r["id"] for r in heldout_records(cfg)})
    steps = {s: split_validation(items, s, trunk["seed"], cc["val_prompts_per_step"]) for s, items in window.items()}
    n_train = sum(len(t) for t, _ in steps.values())
    n_val = sum(len(v) for _, v in steps.values())
    logger.info("trunk %s (seed %d, from %s): rollout steps %d-%d, %d training + %d validation rollouts, K=%d",
                plan.run, trunk["seed"], trunk["source"], plan.window[0], plan.window[1], n_train, n_val, plan.k)

    gen_seconds = 0.0
    if not heldout_ready(cfg, plan, trunk, records):
        t0 = time.perf_counter()
        _child_heldout(plan, config_path, overrides, allow_dirty)
        gen_seconds = time.perf_counter() - t0
        if not heldout_ready(cfg, plan, trunk, records):
            raise RuntimeError(f"{plan.heldout_path} is missing or incomplete after the held-out generation")
        if not plan.smoke:
            hub.upload(plan.out_dir, plan.out_dir.parent, f"critic {plan.run} held-out targets K={plan.k}",
                       exclude=["w*/**"])
    heldout = load_heldout(plan, records)

    chash = config_hash(cfg)
    meta = runmeta.collect(cfg, stage=STAGE, config_path=config_path, overrides=overrides, with_platform=False)
    meta.update(status="running", critic={
        "run": plan.run, "window": list(plan.window), "k": plan.k, "lrs": plan.lrs, "smoke": plan.smoke,
        "config_hash": chash, "trunk": {k: v for k, v in trunk.items() if k != "config"},
        "n_train_rollouts": n_train, "n_val_rollouts": n_val, "heldout_prompts": len(records),
        "heldout_samples": plan.heldout_samples, "heldout_adapter_id": rollout.adapter_sha256(plan.adapter_dir),
        "hf_repo": hf_repo})
    runmeta.write_stage_meta(plan.window_dir, meta)

    full_tokens = projected_full_window_tokens(plan, cc, steps) if plan.smoke else None
    replay = Replay(cfg=cfg, plan=plan, trunk=trunk, chash=chash, steps=steps, heldout=heldout, hub=hub,
                    budget=TokenBudget(cc["micro_batch_tokens"], cc["min_micro_batch_tokens"]),
                    identity=run_identity(cfg, plan, trunk, steps), full_grid_tokens=full_tokens,
                    env=runmeta.session_env(), allow_env_change=allow_env_change)
    try:
        finals: dict[float, dict] = {}
        live: tuple[float, ValueModel] | None = None  # the last LR's critic, still on the GPU
        for i, lr in enumerate(plan.lrs):
            live = None  # free the previous LR's model before building the next
            _free_memory()
            finals[lr], vm = replay.run_lr(lr, i)
            live = (lr, vm) if vm is not None else None
            del vm
        selection = select_lr({lr: row.get("val_token_mse") for lr, row in finals.items()}, cc["selection_tolerance"])
        selected = selection["selected_lr"]
        selection.update(run=plan.run, window=list(plan.window), k=plan.k, lrs=[lr_name(lr) for lr in plan.lrs],
                         finals={lr_name(lr): row for lr, row in finals.items()}, created_at=runmeta.now_iso())
        runmeta.atomic_write_json(plan.window_dir / SELECTION, selection)
        logger.info("selected %s (final validation MSE %s; rule: %s)", lr_name(selected),
                    selection["final_val_token_mse"], selection["rule"])

        ckpt = plan.lr_dir(selected) / CHECKPOINTS / train_opsd.step_name(plan.final_step)
        if live is not None and live[0] == selected:
            vm = live[1]
        else:
            live = None
            _free_memory()
            vm = ValueModel.from_dir(scoring.load_model(cfg, chplatform.device()), ckpt,
                                     gradient_checkpointing=cc["gradient_checkpointing"])
        t0 = time.perf_counter()
        evaluation, prompt_rows = final_evaluation(replay, vm)
        train_opsd._write_parquet(prompt_rows, prompt_rows_schema(), plan.window_dir / CRITIC_EVAL_PROMPTS)
        eval_seconds = time.perf_counter() - t0
        decision = decide(evaluation["EV_heldout"], run=plan.run, k=plan.k, window=plan.window, lr=selected, cc=cc,
                          hf_repo=hf_repo, smoke=plan.smoke)
        report = {"run": plan.run, "window": list(plan.window), "k": plan.k, "selected_lr": selected,
                  "checkpoint": train_opsd._rel(ckpt), "fork_state": train_opsd._rel(
                      plan.trunk_dir / train_opsd.fork_name(plan.k)), **evaluation, "decision": decision,
                  "selection": {k: v for k, v in selection.items() if k != "finals"},
                  "lrs_final": {lr_name(lr): row for lr, row in finals.items()},
                  "heldout_adapter_id": meta["critic"]["heldout_adapter_id"], "config_hash": chash,
                  "created_at": runmeta.now_iso()}
        runmeta.atomic_write_json(plan.window_dir / CRITIC_EVAL, report)
    except BaseException as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:2000], finished_at=runmeta.now_iso(),
                    platform=chplatform.platform_info())
        runmeta.write_stage_meta(plan.window_dir, meta)
        raise

    print_decision(report)
    timing = {"wall_seconds": round(time.time() - wall, 1), "heldout_generation_seconds": round(gen_seconds, 1),
              "final_eval_seconds": round(eval_seconds, 1), **replay.timings, "finished_at": runmeta.now_iso()}
    runmeta.update_timing(plan.window_dir, STAGE, timing)
    meta.update(status="done", finished_at=timing["finished_at"], wall_seconds=timing["wall_seconds"],
                platform=chplatform.platform_info(), oom_halvings=replay.budget.halvings,
                decision=decision["decision"])
    runmeta.write_stage_meta(plan.window_dir, meta)
    if not plan.smoke:
        push_final(plan, hub, selected, cc["checkpoint_every"])
    return report


def final_push_deletes(plan: Plan, selected: float, every: int) -> list[str]:
    """Remote paths (relative to the window dir) removed once the grid is done: each non-selected LR keeps only
    its final checkpoint (no intermediate checkpoints, no optimizer state). The selected LR keeps every checkpoint
    and its resume state. From the checkpoint schedule, not local files: a resumed run may not have them all."""
    delete = []
    for lr in plan.lrs:
        if lr != selected:
            name = lr_name(lr)
            delete.append(f"{name}/{RESUME}/**")
            delete += [f"{name}/{CHECKPOINTS}/{train_opsd.step_name(n)}/**"
                       for n in checkpoint_steps(plan.window, every) if n != plan.final_step]
    return delete


def push_final(plan: Plan, hub: CriticHub, selected: float, every: int) -> None:
    """The window's selection.json, critic_eval.json + critic_eval_prompts.parquet, run_meta.json and timing.json,
    plus final_push_deletes."""
    hub.upload(plan.window_dir, plan.out_dir.parent, f"critic {plan.run} {plan.window_dir.name} done",
               exclude=["lr_*/**"], delete=final_push_deletes(plan, selected, every))


def projected_full_window_tokens(plan: Plan, cc: Mapping, steps: Mapping[int, tuple[list, list]]) -> float:
    """Smoke: training tokens (prompt + completion) of one LR over the configured full window, from the trunk's
    metrics.jsonl (completion tokens per step) and the mean prompt length seen here."""
    lo, hi = cc["window"]
    items = [it for t, v in steps.values() for it in (*t, *v)]
    prompt_mean = float(np.mean([len(it["student_prompt_ids"]) for it in items])) if items else 0.0
    per_step = max(1, len(items) // max(1, len(steps)))
    train_frac = float(np.mean([len(t) / max(1, len(t) + len(v)) for t, v in steps.values()])) if steps else 1.0
    rows = [r for r in train_opsd.read_rows(plan.trunk_dir / train_opsd.METRICS)
            if lo <= r.get("rollout_step", -1) <= hi]
    if len(rows) == hi - lo + 1:
        completion = sum(r["n_tokens"] for r in rows)
        sequences = sum(r.get("n_sequences", per_step) for r in rows)
    else:
        completion = float(np.mean([len(it["completion_token_ids"]) for it in items])) * per_step * (hi - lo + 1)
        sequences = per_step * (hi - lo + 1)
    return train_frac * (completion + prompt_mean * sequences)


def print_decision(report: Mapping) -> None:
    d = report["decision"]
    lines = [
        "", "=" * 100,
        f"critic {report['run']} window {report['window'][0]}-{report['window'][1]} K={report['k']} "
        f"selected lr {report['selected_lr']:g}",
        f"  EV_heldout (V(s_0) vs p_hat_K, {report['n_prompts']} prompts) = {_fmt(report['EV_heldout'])}   "
        f"noise ceiling {_fmt(report['noise_ceiling'])}   EV/ceiling {_fmt(report['ev_over_ceiling'])}   "
        f"EV vs base p_hat {_fmt(report['ev_vs_base_p_hat'])}",
        f"  report only (no gate): EV_heldout 95% bootstrap CI {_fmt(report['EV_heldout_bootstrap']['low'])}.."
        f"{_fmt(report['EV_heldout_bootstrap']['high'])}   bias {_fmt(report['heldout_v0_bias_pK'])}   MAE "
        f"{_fmt(report['heldout_v0_mae_pK'])}   OLS p_hat_K = {_fmt(report['heldout_v0_ols_intercept_pK'])} + "
        f"{_fmt(report['heldout_v0_ols_slope_pK'])} x V(s_0)",
        f"  DECISION: {d['decision']}: {d['message']}",
        f"  next command: {d['next_command'] or '(none: see the decision)'}",
        "=" * 100, "",
    ]
    print("\n".join(lines), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scripts/train_critic.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides, e.g. critic.eps=1e-6")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config file (default {DEFAULT_CONFIG})")
    parser.add_argument("--run", required=True, help="Phase A trunk run, e.g. van-s0 (runs/phaseA/<run>)")
    parser.add_argument("--window", default=None, help="rollout steps LO-HI (default critic.window, e.g. 0-49)")
    parser.add_argument("--k", type=int, default=None, help="fork step K (default critic.fork_step)")
    parser.add_argument("--lrs", default=None, help="comma-separated adapter LRs (default critic.lrs)")
    parser.add_argument("--hf_repo", default=None, help="private HF dataset repo: pull inputs, push outputs")
    parser.add_argument("--smoke", action="store_true",
                        help="smoke test: critic.smoke steps, 1 LR, a few held-out prompts; runs/critic_smoke, no push")
    parser.add_argument("--allow_dirty", action="store_true",
                        help="start even if the git tree has uncommitted changes (run_meta records git diff --stat)")
    parser.add_argument("--allow_env_change", action="store_true",
                        help="resume an LR even if Python, torch, vLLM, transformers, PEFT, eval-anything, "
                             "math-verify, the GPU or the backend differ from its first session (recorded in its "
                             "manifest.json)")
    parser.add_argument("--stage", choices=("all", "heldout"), default="all",
                        help="heldout: only generate heldout_pK.parquet (the pipeline runs it as a child process)")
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
        plan = make_plan(cfg, args.run, window=parse_window(args.window) if args.window else None, k=args.k,
                         lrs=parse_lrs(args.lrs) if args.lrs else None, smoke=args.smoke)
    except (ConfigError, ValueError) as exc:
        parser.error(str(exc))
    try:
        runmeta.require_clean_tree(args.allow_dirty)
    except runmeta.DirtyTreeError as exc:
        logger.error("%s", exc)
        return 2
    try:
        if args.stage == "heldout":
            return stage_heldout(cfg, plan)
        run_pipeline(cfg, plan, config_path=args.config, overrides=list(args.overrides), hf_repo=args.hf_repo,
                     allow_dirty=args.allow_dirty, allow_env_change=args.allow_env_change)
    except (ResumeError, HeldoutLeakError) as exc:
        logger.error("%s", exc)
        return 2
    return 0
