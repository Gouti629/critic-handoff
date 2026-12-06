"""The sideways critic (Phase A -> critic -> Phase B): train a value model offline on a Phase A trunk's rollouts,
pick its learning rate, and decide whether Phase B can fork at K with it.

  python scripts/train_critic.py --run van-s0 --hf_repo USER/REPO        full grid (README, "Critic")
  python scripts/train_critic.py --run van-s1 --lrs 3e-05 --hf_repo ...  another trunk, the LR selected on seed 0
  python scripts/train_critic.py --run van-s0 --smoke --hf_repo ...      A100 smoke test (~10 min, no push)

Every number is in configs/critic.yaml. The pipeline:
  1. pull what is missing from the Hub: the window's rollouts/step_XXXX.parquet, adapters/step_00K0, the trunk's
     metrics.jsonl and run_meta.json, and this critic's own outputs (resume after a disconnect)
  2. held-out targets, in a child process (vLLM's GPU memory goes when it exits): heldout_samples samples per
     critic_heldout prompt from the fork adapter, graded in the GradingPool -> heldout_pK.parquet, p_hat_K
  3. per LR, a chronological replay of the window (critic.ValueModel, train_on_items): each rollout step's
     training prompts shuffled into minibatches_per_step minibatches, each prompt with all of its rollouts, 1
     epoch; online metrics from each minibatch's own forward pass, before its update, so out of sample;
     checkpoint, validation and held-out EVs and a resume state every checkpoint_every rollout steps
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
from collections import defaultdict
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
from critic_handoff.config import ConfigError, derive_seed, load_config, repo_root, resolve_path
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
EVAL_SPEEDUP = 3.0  # projections: a no-grad forward vs a checkpointed forward + backward, per token
ROLLOUT_COLUMNS = ("step", "prompt_id", "sample_idx", "student_prompt_ids", "completion_token_ids", "reward",
                   "truncated", "student_logprob_sampled", "teacher_logprob_sampled")
LOCAL_ONLY = ("*.tmp/**", "**/*.tmp/**", "*.old/**", "**/*.old/**")  # never uploaded
# critic.* settings that do not change a replay's trajectory: a resume may change them.
OPERATIONAL_KEYS = ("trunk_root", "out_root", "smoke_root", "window", "fork_step", "lrs", "micro_batch_tokens",
                    "min_micro_batch_tokens", "gradient_checkpointing", "checkpoint_every", "heldout_samples",
                    "heldout_file", "selection_tolerance", "gate_ev", "bottleneck_ev", "ladder", "position_bins",
                    "relative_bins", "calibration_bins", "smoke")
_OOM = tuple(e for e in {getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)}
             if e is not None)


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
                     ("heldout_samples", 2), ("relative_bins", 1), ("calibration_bins", 1)):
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


def config_hash(cfg: Mapping) -> str:
    """What shapes a replay: model, LoRA, data pins, PROMPT_VERSION and critic.* outside OPERATIONAL_KEYS."""
    cc = {k: v for k, v in cfg["critic"].items() if k not in OPERATIONAL_KEYS}
    payload = {"model": cfg["model"], "lora": cfg["lora"], "revisions": config_revisions(cfg), "critic": cc,
               "prompt_version": prompts.PROMPT_VERSION}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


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
    """arm, seed and resolved config of the Phase A trunk, from its run_meta.json (or the run name <arm>-s<seed>)."""
    stage = (runmeta.read_run_meta(trunk_dir).get("stages") or {}).get(train_opsd.STAGE) or {}
    tc = (stage.get("config") or {}).get("train") or {}
    if "seed" in tc:
        return {"arm": tc.get("arm"), "seed": int(tc["seed"]), "config": stage.get("config"),
                "git": stage.get("git"), "source": "run_meta.json"}
    arm, sep, seed = run.rpartition("-s")
    if not (sep and seed.isdigit()):
        raise ValueError(f"cannot tell the trunk seed of {run!r}: no {trunk_dir / runmeta.RUN_META} and the run name "
                         "is not <arm>-s<seed>")
    return {"arm": arm, "seed": int(seed), "config": None, "git": None, "source": "run name"}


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
                      "student_prompt_ids": list(row["student_prompt_ids"]),
                      "completion_token_ids": list(row["completion_token_ids"]), "reward": int(row["reward"]),
                      "truncated": bool(row.get("truncated")), "r": r})
    return items


def load_window(trunk_dir: Path, window: tuple[int, int]) -> dict[int, list[dict]]:
    lo, hi = window
    out = {}
    for s in range(lo, hi + 1):
        path = trunk_dir / train_opsd.ROLLOUTS_DIR / f"{train_opsd.step_name(s)}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing (pull it with --hf_repo, or check the window)")
        out[s] = load_rollout_step(path, s)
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


def online_metrics(items: Sequence[Mapping], values: Sequence[np.ndarray]) -> dict:
    """Out-of-sample metrics of a rollout step from V computed before each minibatch's own update.

    ev_token: EV of V(s_t) vs R pooled over the step's tokens. ev_v0: EV of V(s_0) vs the mean reward of the
    prompt's rollouts in the step. H5 (credit agreement): Spearman(r_t, delta_t) pooled over tokens, and the mean of
    per-sequence Spearman, r_t = teacher - student log-prob of the sampled token, delta_t = TD error (stats.td_deltas).
    """
    kept = [(it, v) for it, v in zip(items, values) if v is not None and len(v)]
    out = {"loss": None, "ev_token": None, "ev_v0": None, "v_mean": None, "h5_spearman_pooled": None,
           "h5_spearman_seq_mean": None, "h5_n_seq": 0}
    if not kept:
        return out
    R_tok = np.concatenate([np.full(len(v), float(it["reward"])) for it, v in kept])
    V_tok = np.concatenate([np.asarray(v, dtype=np.float64) for _, v in kept])
    by_prompt: dict[str, list[float]] = defaultdict(list)
    for it in items:
        by_prompt[it["prompt_id"]].append(float(it["reward"]))
    prompt_mean = {pid: float(np.mean(r)) for pid, r in by_prompt.items()}
    out.update(loss=stats.mse(R_tok, V_tok), ev_token=stats.explained_variance(R_tok, V_tok),
               v_mean=float(V_tok.mean()),
               ev_v0=stats.explained_variance([prompt_mean[it["prompt_id"]] for it, _ in kept],
                                              [float(v[0]) for _, v in kept]))
    with_r = [(it, v) for it, v in kept if it.get("r") is not None and len(it["r"]) == len(v)]
    if with_r:
        deltas = [stats.td_deltas(v, it["reward"]) for it, v in with_r]
        out["h5_spearman_pooled"] = stats.spearman(np.concatenate([it["r"] for it, _ in with_r]),
                                                   np.concatenate(deltas))
        per_seq = [stats.spearman(it["r"], d) for (it, _), d in zip(with_r, deltas)]
        per_seq = [x for x in per_seq if x is not None]
        out["h5_spearman_seq_mean"] = float(np.mean(per_seq)) if per_seq else None
        out["h5_n_seq"] = len(per_seq)
    return out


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
    scheduler. The online metrics (ev_token, ev_v0, H5) come from those same forward passes, before the
    minibatch's update. No prompt spans two minibatches, so every rollout's V is computed before any update on its
    prompt and the metrics are out of sample; split by rollout, a prompt's rollouts in later minibatches would be
    scored after training on its other rollouts. A CUDA OOM discards the minibatch's partial gradient, halves
    ``budget`` and redoes the minibatch.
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
            while True:
                try:
                    mb_values, _sse, n_valid, n_batches = _minibatch_backward(value_model, mb, budget.tokens)
                    break
                except _OOM:
                    pass
                optimizer.zero_grad(set_to_none=True)
                _free_memory()
                budget.halve("training minibatch")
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


def heldout_ready(plan: Plan, expected_ids: Sequence[str]) -> bool:
    """heldout_pK.parquet exists, was sampled with this fork adapter, and has every prompt x sample."""
    import pyarrow.parquet as pq

    if not plan.heldout_path.is_file() or not (plan.adapter_dir / checkpoint.ADAPTER_WEIGHTS).is_file():
        return False
    table = pq.read_table(plan.heldout_path, columns=["prompt_id", "adapter_id"])
    sha = rollout.adapter_sha256(plan.adapter_dir)
    if set(table.column("adapter_id").to_pylist()) != {sha}:
        logger.warning("%s was sampled with another adapter than %s: regenerating", plan.heldout_path, plan.adapter_dir)
        return False
    ids = table.column("prompt_id").to_pylist()
    if sorted(set(ids)) != sorted(expected_ids) or len(ids) != len(expected_ids) * plan.heldout_samples:
        logger.warning("%s does not hold %d prompts x %d samples: regenerating", plan.heldout_path, len(expected_ids),
                       plan.heldout_samples)
        return False
    return True


def generate_heldout(cfg: Mapping, plan: Plan, trunk: Mapping, records: Sequence[Mapping]) -> dict:
    """Child-process stage: sample heldout_samples completions per held-out prompt from the fork adapter (student
    prompt, cfg sampling: T 1.0, top_p 1.0, 2048 tokens, thinking off), grade them, write heldout_pK.parquet."""
    started = time.perf_counter()
    pool, _ = data.load_train_pool(cfg)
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
               "created_at": runmeta.now_iso(), "p_hat_k": p_hat}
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
    """This critic's outputs that a disconnected run left on the Hub only (globs relative to <out_root>/<run>)."""
    out = [p.name for p in (plan.heldout_path, plan.heldout_path.with_suffix(".json")) if not p.is_file()]
    window_rel = plan.window_dir.name
    for lr in plan.lrs:
        rel = f"{window_rel}/{lr_name(lr)}"
        if not (plan.lr_dir(lr) / METRICS).is_file():
            out += [f"{rel}/{METRICS}", f"{rel}/{EVALS}", f"{rel}/{RESUME}/**",
                    f"{rel}/{CHECKPOINTS}/{train_opsd.step_name(plan.final_step)}/**"]
    return out


def pull_missing(plan: Plan, hub: CriticHub) -> None:
    trunk_root, out_root = plan.trunk_dir.parent, plan.out_dir.parent
    hub.pull(plan.trunk_dir, trunk_root, trunk_missing(plan))
    if not plan.smoke:
        hub.pull(plan.out_dir, out_root, outputs_missing(plan))
    still = [p for p in trunk_missing(plan) if p not in (train_opsd.METRICS, runmeta.RUN_META)]
    if still:
        raise FileNotFoundError(f"{plan.trunk_dir} lacks {still[:5]}{' ...' if len(still) > 5 else ''}"
                                f"{'' if hub.repo else ' (pass --hf_repo to pull them)'}")


# ----------------------------------------------------------------------------------------------- replay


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
    full_grid_tokens: float | None = None  # smoke: projected training tokens of one full-window LR
    timings: dict = field(default_factory=dict)

    @property
    def cc(self) -> Mapping:
        return self.cfg["critic"]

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
        row = {"step": step, "val_token_mse": stats.mse(R, V), "val_token_ev": stats.explained_variance(R, V),
               "val_ev_v0": online_metrics(val, values)["ev_v0"], "val_n_rollouts": len(val),
               "val_n_tokens": int(R.size), "heldout_ev_pK": stats.explained_variance(self.heldout["p_hat_k"], v0),
               "heldout_mse_pK": stats.mse(self.heldout["p_hat_k"], v0),
               "heldout_ev_base": stats.explained_variance(base[has_base], v0[has_base]),
               "heldout_v0_mean": float(v0.mean()), "heldout_n_prompts": len(v0),
               "checkpoint": f"{CHECKPOINTS}/{train_opsd.step_name(step)}",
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
        final_ckpt = lr_dir / CHECKPOINTS / train_opsd.step_name(final)
        done = [r for r in train_opsd.read_rows(lr_dir / EVALS) if r.get("step") == final]
        if done and (final_ckpt / HEAD_WEIGHTS).is_file():
            logger.info("%s: already done (final validation MSE %s)", lr_name(lr), _fmt(done[-1]["val_token_mse"]))
            return done[-1], None
        started = time.perf_counter()
        vm = build_value_model(self.cfg, lr_seed(self.trunk["seed"], lr))
        optimizer, scheduler = make_optimizer(self.cfg, vm, lr)
        state = checkpoint.read_state_meta(lr_dir / RESUME)
        lo, hi = plan.window
        start = lo
        if state is not None:
            self.check_resume(state, lr, lr_dir)
            checkpoint.load_state(lr_dir / RESUME, model=vm, optimizer=optimizer, scheduler=scheduler)
            start = int(state["next_step"])
            logger.info("%s: resumed from %s at rollout step %d", lr_name(lr), lr_dir / RESUME, start)
        elif (lr_dir / METRICS).exists():
            logger.warning("%s has outputs but no resume state: starting this LR over", lr_dir)
        reset_lr_dir(lr_dir, lo, start)
        if start == lo:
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
            logger.info("%s step %d/%d: online MSE %s EV %s EV(V0) %s H5 rho %s | grad %.3f%s | %d tokens %.1fs "
                        "(%.0f tok/s, %d micro-batches)", lr_name(lr), s, hi, _fmt(row["loss"]),
                        _fmt(row["ev_token"]), _fmt(row["ev_v0"]), _fmt(row["h5_spearman_pooled"]),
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


def final_evaluation(replay: Replay, vm: ValueModel) -> dict:
    """critic_eval.json's numbers for one critic on the held-out rollouts (heldout_pK)."""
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
    return {
        "EV_heldout": ev, "noise_ceiling": ceiling,
        "ev_over_ceiling": ev / ceiling if ev is not None and ceiling else None,
        "ev_vs_base_p_hat": stats.explained_variance(base[has_base], v0[has_base]),
        "mse_vs_p_hat_k": stats.mse(p_k, v0), "v0_mean": float(v0.mean()), "p_hat_k_mean": float(p_k.mean()),
        "n_prompts": len(v0), "n_samples": h["n_samples"], "n_rollouts": len(h["items"]),
        "token_ev_vs_R": stats.explained_variance(R, V), "token_mse_vs_R": stats.mse(R, V), "n_tokens": int(R.size),
        "ev_by_position": {"absolute": stats.ev_by_bin(abs_idx, abs_labels, R, V),
                           "relative": stats.ev_by_bin(rel_idx, rel_labels, R, V)},
        "calibration": stats.calibration(v0, p_k, cc["calibration_bins"]),
    }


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
    if heldout_ready(plan, [r["id"] for r in records]):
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


def run_pipeline(cfg: Mapping, plan: Plan, *, config_path: str, overrides: Sequence[str], hf_repo: str | None,
                 allow_dirty: bool) -> dict:
    cc = cfg["critic"]
    wall = time.time()
    hub = CriticHub(hf_repo)
    if hf_repo and not plan.smoke:
        hub.check()
    elif not plan.smoke:
        logger.warning("no --hf_repo: outputs stay on this machine, and a disconnect cannot resume from the Hub")
    plan.window_dir.mkdir(parents=True, exist_ok=True)
    pull_missing(plan, hub)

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
    if not heldout_ready(plan, [r["id"] for r in records]):
        t0 = time.perf_counter()
        _child_heldout(plan, config_path, overrides, allow_dirty)
        gen_seconds = time.perf_counter() - t0
        if not heldout_ready(plan, [r["id"] for r in records]):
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
                    full_grid_tokens=full_tokens)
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
        evaluation = final_evaluation(replay, vm)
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
    """The window's selection.json, critic_eval.json, run_meta.json and timing.json, plus final_push_deletes."""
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
                     allow_dirty=args.allow_dirty)
    except (ResumeError, HeldoutLeakError) as exc:
        logger.error("%s", exc)
        return 2
    return 0
