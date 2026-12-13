"""Phase B: the PPO handoff from Phase A's OPSD fork at K (README, "Phase B").

Each vanilla Phase A trunk (<trunk_root>/van-s<seed>) forks at K = phaseB.fork_step into four branches, each trained
for N_B = phaseB.steps policy steps: rollout steps K .. K+N_B-1 produce policy steps K+1 .. K+N_B.
  b1  OPSD-continue: Phase A's vanilla OPSD step (train_opsd.Trainer's sample_batch / opsd_pass / opsd_update)
  b2  PPO + the sideways critic: its selected checkpoint at K (train_critic's output; weights only)
  b3  PPO + a fresh critic, first trained for 10 critic-only steps on frozen pi_K rollouts (rollout steps 100..109)
  b4  PPO + a fresh critic, no warm-up
The PPO branches come in two variants (v1.4): the 10-step ramp (configs/phaseB.yaml, b1-b4: the primary design) and
the switch at K (configs/phaseB_switch.yaml, phaseB.ramp_steps 1: alpha = 1 from the first update; b2 and b4). A run
is b1-<trunk>, or <branch>-ramp<R>-<trunk> / <branch>-switch-<trunk> (run_name); its directory and Hub path carry
the name and its state.json and run_meta the variant, so a run never resumes or writes into another variant's.
Every branch starts from the fork's policy adapter with a fresh AdamW (Phase A's settings: warmup, then constant) and
samples Phase A's prompts with Phase A's rollout seeds, so the four branches of a seed share their first batch, and
probes as Phase A does (the trunk's probe set, the shared probe file).

One model holds the frozen bf16 base, the policy adapter "default" (vLLM is given it alone), a frozen copy of pi_K
("pi_K", for the KL to pi_K) and, for b2-b4, the critic: adapter "v" + value head (critic.ValueModel). PEFT's
set_adapter freezes every adapter but the active one: ValueModel.activated() and with_adapter() switch adapters and
restore requires_grad, and every training forward runs its backward under the same adapter (gradient checkpointing
recomputes the forward during backward).

A fresh start (and the pilot) first checks the platform anchors, before any generation or update (check_anchors; a
failure is a TrunkError, exit 2, with the measured and expected values; a resume skips them):
  1. the policy is the trunk's pi_K: its probe_D on the trunk's probe set equals the probe_D the trunk recorded at
     rollout step K (phaseB.anchors.probe_rel_tol, relative)
  2. vLLM gets exactly the fork: the adapter saved for vLLM holds the fork adapter's tensors (torch.equal)
  3. b2: the critic is the sideways critic: its V(s_0) on the critic pipeline's held-out prompts equals the values
     that pipeline recorded for it (critic_eval_prompts.parquet, phaseB.anchors.v0_abs_tol)
  4. every branch: the prompts render as on the A100: the stored prompt ids of the held-out targets (student) and of
     the shared probe file (student, teacher; teacher with thinking for train.teacher_thinking) equal what this run's
     tokenizer and prompts.encode render now, exactly
  5. every branch: the grader grades as on the A100: every held-out completion, regraded, gets its stored reward
     wherever both gradings are "ok"
Then, before the first policy update (b3: after its warm-up), H2: the branch's critic on the critic pipeline's held-out
targets (pi_K's samples of its 200 held-out prompts): EV of V(s_0) against p_hat_K, its bootstrap CI, bias and noise
ceiling (critic_heldout_K.parquet and .json, run_meta phaseB.critic_heldout_K, the first metrics row).

A PPO step (rollout step s, producing policy step s+1, alpha = ppo.ramp_alpha(s+1, K, ramp_steps)):
  1. vLLM samples P x G with the current policy, graded (Trainer.sample_batch); the probes on Phase A's schedule
  2. no grad, before any update: the old log-probs from the training model (never vLLM's) and the policy's entropy,
     computed in the micro-batches the first epoch will use, so rho = 1 exactly on its first minibatch; at K and on
     probe steps only (kl_step), the pi_K forward and KL(pi_theta || pi_K); V(s_t)
  3. ppo.gae twice: lambda_actor -> advantages, whitened over the batch's valid tokens; lambda_critic (1) -> the
     value targets, which are R at every valid token (checked, after checking that V and the advantages are finite)
  4. the first step of a ramp only: the ramp constant C_b (ppo.ramp_constant over the first epoch's minibatches),
     stored; never with the switch, which needs neither C_b nor the teacher
  5. epochs x prompt-grouped minibatches: the blended policy update (ppo.blended_backward with alpha and C_b; the
     teacher's logits only while alpha < 1), clip, AdamW; then a critic update on the same minibatch (value loss
     against R), clip, AdamW. ppo.check_rho on the first minibatch of the first epoch, before its update
  6. a sampler gap above train.sampler_gap_stop, a non-finite V or advantage, a failed rho check or a non-finite loss
     or gradient norm stops the run with the state after s updates saved (taken before the step's first update):
     exit code 3. A non-finite stop (NON_FINITE_REASONS) is terminal (v1.5): its policy is saved as adapters/step_<s>
     with its sha256 in the stop's record, and resume_point refuses the run as unstable; a sampler-gap or rho stop is
     fixed and resumed. b1 included: Phase A's non-finite guard (opsd_update) is always on in Phase B, and
     train.stop_on_probe_rise must be null (Phase B has no probe-rise rule)
After the last update of a run (not a pilot), KL(pi_final || pi_K) and kl_to_base of the final policy on the last
batch go into the last metrics row (final_kl_to_pi_K, final_kl_to_base). Outputs, resume and Hub pushes follow Phase A
(README). With --hf_repo, a fresh start is refused when the Hub already
holds the run (check_hub_copy): the message gives the pull command that restores it; --restart_from_k starts over,
and its first push deletes the run's remote files.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import json
import logging
import math
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from critic_handoff import (
    checkpoint,
    data,
    evaluation,
    grading,
    losses,
    ppo,
    prompts,
    rollout,
    runmeta,
    scoring,
    stats,
    train_critic,
    train_opsd,
)
from critic_handoff import platform as chplatform
from critic_handoff.config import ConfigError, derive_seed, load_config, repo_root, resolve_path
from critic_handoff.critic import HEAD_CONFIG, HEAD_WEIGHTS, ValueModel, _active_adapter, _lora_flags, _restore_flags
from critic_handoff.train_opsd import EarlyStopped, ResumeError, _timer, _write_parquet, read_rows, step_name

logger = logging.getLogger("phaseB")

DEFAULT_CONFIG = "configs/phaseB.yaml"
STAGE = "phaseB"
BRANCHES = ("b1", "b2", "b3", "b4")
PPO_BRANCHES = ("b2", "b3", "b4")
SIDEWAYS, WARMUP = "b2", "b3"  # the branch with the sideways critic; the branch whose fresh critic warms up first
PRIMARY_RAMP_STEPS = 10  # the pre-registered ramp (configs/phaseB.yaml): b1 has no ramp and runs only with it
POLICY = "default"  # PEFT's name: save_pretrained writes it at the directory root, where vLLM reads it
REF = "pi_K"  # a frozen copy of the fork policy
CRITICS_DIR = "critic"  # critic/step_XXXX/: ValueModel.save of the critic after XXXX policy steps
WARMUP_DIR = "warmup"  # b3: warmup/step_XXXX.parquet and warmup/metrics.jsonl
HELDOUT_K = "critic_heldout_K"  # H2: critic_heldout_K.parquet (per prompt) and critic_heldout_K.json (summary)
PILOT_REPORT = "pilot_report.json"
PILOT_EVAL_DIR = "pilot_eval"  # the pilot's MATH-500-alone eval
STATE_FILE = checkpoint.STATE_FILE
ADAPTER_CONFIG = "adapter_config.json"
# the files of a resume state (state.json aside): a state missing one is incomplete and is refused
POLICY_PARTS = (f"policy/{checkpoint.ADAPTER_WEIGHTS}", f"policy/{ADAPTER_CONFIG}", "policy_optimizer.pt",
                "policy_scheduler.pt", "rng.pt")
CRITIC_PARTS = (f"critic/{checkpoint.ADAPTER_WEIGHTS}", f"critic/{ADAPTER_CONFIG}", f"critic/{HEAD_WEIGHTS}",
                f"critic/{HEAD_CONFIG}", "critic_optimizer.pt", "critic_scheduler.pt")
# what Phase B reads from the trunk's fork state (and pulls from the Hub): its sha256 is the fork state's identity
FORK_FILES = (f"{checkpoint.ADAPTER_SUBDIR}/{checkpoint.ADAPTER_WEIGHTS}",
              f"{checkpoint.ADAPTER_SUBDIR}/{ADAPTER_CONFIG}", STATE_FILE)
# a Hub copy of a run: a fresh start that found either file would push new steps over that run's
REMOTE_MARKERS = (f"{train_opsd.RESUME_DIR}/{STATE_FILE}", train_opsd.METRICS)
# what a resume keeps in run_meta from the session that started the run: the start's own measurements
CARRIED_META = ("anchors", "critic_heldout_K", "warmup")
# the stop reasons of a non-finite loss, gradient norm, value or advantage (PhaseB.ppo_step; b1 through Phase A's
# Trainer.stop_non_finite): terminal (v1.5). Such a run is unstable, never resumed (resume_point), and enters the
# analysis with its last policy carried forward (scripts/eval_final.py, scripts/phaseB_report.py)
NON_FINITE_REASONS = ("non_finite", "non_finite_values")
TIMING_KEYS = ("generate", "grade", "probe", "old_logprobs", "values", "ramp_constant", "teacher", "policy_update",
               "critic_update", "save", "eval", "push")
KL_REF_ATOL = 1e-6  # at the fork, before any update, KL(pi_theta || pi_K) must be 0: the policy is the fork's
HASH_VERSION = 1  # Phase B's config hash formula (config_hash), recorded in resume states
# Phase B settings a resume may change, besides Phase A's (train_opsd.OPERATIONAL_KEYS): none shapes the trajectory.
OPERATIONAL_KEYS = (
    *train_opsd.OPERATIONAL_KEYS,
    "phaseB.trunk_root", "phaseB.critic_root", "phaseB.out_root", "phaseB.pilot_root",  # where files are
    "phaseB.steps",  # run length: the warmup-then-constant LRs and the ramp ignore it
    "phaseB.eval_every", "phaseB.eval_always",  # when evals run: they read the adapter only
    "phaseB.pilot",  # the pilot's projection settings: printing only
    "phaseB.critic.selection",  # where the selected LR is read: the LR itself is recorded and compared
    "phaseB.critic.micro_batch_tokens", "phaseB.critic.min_micro_batch_tokens",  # deferred normalization: exact
    "phaseB.anchors",  # the start-up checks' tolerances: they decide whether a run starts, never what it computes
    "phaseB.critic_heldout",  # H2's bootstrap: a measurement of the critic at K that no step reads
    "phaseB.final_eval",  # scripts/eval_final.py's settings: evals never feed training
    "phaseB.analysis",  # scripts/phaseB_report.py's decision rules: the analysis reads the runs, never the reverse
)
# decision 5 (v1.4): the run order on the MI300X, each stage only if it fits the hours left. A run is (branch, kind,
# trunk seed), kind "ramp" (configs/phaseB.yaml) or "switch" (configs/phaseB_switch.yaml); b1 is "ramp" (no variant).
PRIMARY_SEEDS, EXTRA_SEED = (0, 1), 2
STAGE_PLAN = (
    ("pilot", "the pilot", ()),
    ("base_eval", "the base-model eval (scripts/eval_final.py --standard: both sets, mean@4)", ()),
    ("primary", "primary b1-b4 (ramp) x seeds 0, 1", tuple((b, "ramp", s) for s in PRIMARY_SEEDS for b in BRANCHES)),
    ("switch", "switch b2, b4 x seeds 0, 1", tuple((b, "switch", s) for s in PRIMARY_SEEDS for b in ("b2", "b4"))),
    ("final_evals", "final evals (MATH-500 mean@16) of what is done", ()),
    # v1.5.1: a seed-2 run is planned only with its two mean@16 final evals (seed 2's pi_K eval with its first run),
    # counted in its hours: there is no separate seed-2 eval stage, since the report pools seed 2 only at mean@16
    ("seed2", "seed 2: b2, b4, b2-switch, b4-switch, b3, b1, each with its final evals (MATH-500 mean@16; seed 2's "
              "pi_K with the first)",
     tuple((b, k, EXTRA_SEED) for b, k in (("b2", "ramp"), ("b4", "ramp"), ("b2", "switch"), ("b4", "switch"),
                                           ("b3", "ramp"), ("b1", "ramp")))),
)


class TrunkError(ValueError):
    """The trunk, its fork state or the critic's files are missing or do not match this Phase B config, or a start-up
    anchor failed."""


class HubCopyError(ResumeError):
    """--hf_repo, a fresh start: the Hub already holds this run (its resume state or metrics)."""


class NonFiniteValues(RuntimeError):
    """V(s_t) or an advantage of the batch is not finite (PhaseB.advantages): the step stops before any update."""

    def __init__(self, message: str, info: Mapping):
        super().__init__(message)
        self.info = dict(info)


# ------------------------------------------------------------------------------------------------ config


def _number(value) -> bool:
    return train_opsd._is_number(value) and math.isfinite(value)


def validate_config(cfg: Mapping) -> None:
    """Phase B checks on top of Phase A's (train_opsd.validate_config: the policy, sampling and pool are Phase A's)."""
    train_opsd.validate_config(cfg)
    pb, tc = cfg.get("phaseB"), cfg["train"]
    if not isinstance(pb, Mapping):
        raise ConfigError("a Phase B config needs a phaseB section (see configs/phaseB.yaml)")
    if pb.get("branch") not in BRANCHES:
        raise ConfigError(f"phaseB.branch must be one of {list(BRANCHES)}, got {pb.get('branch')!r}")
    if tc["arm"] != "van" or tc.get("sq_weight_cap_nats") is not None:
        raise ConfigError("Phase B forks the vanilla trunks: train.arm must be van and train.sq_weight_cap_nats null")
    if tc.get("stop_on_probe_rise") is not None:
        raise ConfigError(f"train.stop_on_probe_rise must be null in Phase B, got {tc['stop_on_probe_rise']!r}: "
                          "Phase B has no probe-rise rule (no branch applies it); its non-finite guard is always on")

    def integer(where, key, low, prefix):
        value = where.get(key)
        if not (train_opsd._is_int(value) and value >= low):
            raise ConfigError(f"{prefix}.{key} must be an integer >= {low}, got {value!r}")

    def span(value, what):
        if not (isinstance(value, list) and len(value) == 2 and all(train_opsd._is_int(v) for v in value)
                and 0 <= value[0] <= value[1]):
            raise ConfigError(f"{what} must be [lo, hi] with 0 <= lo <= hi, got {value!r}")

    def section(key):
        value = pb.get(key)
        if not isinstance(value, Mapping):
            raise ConfigError(f"phaseB.{key} must be a mapping (see configs/phaseB.yaml)")
        return value

    for key in ("fork_step", "steps", "ramp_steps", "eval_every"):
        integer(pb, key, 1, "phaseB")
    if pb["branch"] == "b1" and pb["ramp_steps"] != PRIMARY_RAMP_STEPS:
        raise ConfigError(f"phaseB.branch b1 has no ramp: it runs only with configs/phaseB.yaml (phaseB.ramp_steps "
                          f"{PRIMARY_RAMP_STEPS}), got phaseB.ramp_steps={pb['ramp_steps']}")
    for key in ("trunk_root", "critic_root", "out_root", "pilot_root"):
        if not (isinstance(pb.get(key), str) and pb[key]):
            raise ConfigError(f"phaseB.{key} must be a path")
    always = pb.get("eval_always")
    if not (isinstance(always, list) and all(train_opsd._is_int(a) and a >= 1 for a in always)):
        raise ConfigError(f"phaseB.eval_always must be a list of steps after K (>= 1), got {always!r}")
    span(pb.get("warmup_rollout_steps"), "phaseB.warmup_rollout_steps")
    K, N, lo = pb["fork_step"], pb["steps"], pb["warmup_rollout_steps"][0]
    if K + N > lo:
        raise ConfigError(f"phaseB.fork_step + phaseB.steps = {K} + {N} = {K + N} must be <= {lo}: rollout steps from "
                          f"{lo} on are B3's warm-up prompts (phaseB.warmup_rollout_steps)")
    pp = section("ppo")
    if not (_number(pp.get("clip_eps")) and 0 < pp["clip_eps"] < 1):
        raise ConfigError(f"phaseB.ppo.clip_eps must be in (0, 1), got {pp.get('clip_eps')!r}")
    integer(pp, "epochs", 1, "phaseB.ppo")
    integer(pp, "minibatches", 1, "phaseB.ppo")
    if not (_number(pp.get("lambda_actor")) and 0 <= pp["lambda_actor"] <= 1):
        raise ConfigError(f"phaseB.ppo.lambda_actor must be a number in [0, 1], got {pp.get('lambda_actor')!r}")
    if pp.get("lambda_critic") != 1.0:
        raise ConfigError(f"phaseB.ppo.lambda_critic must be 1.0 (the value target is the reward R at every "
                          f"position, the critic's own target), got {pp.get('lambda_critic')!r}")
    if pp.get("gamma") != 1.0:
        raise ConfigError(f"phaseB.ppo.gamma must be 1.0: the lambda_critic = 1 returns are the reward R at every "
                          f"position (the critic's target) only without a discount, got {pp.get('gamma')!r}")
    if not (_number(pp.get("rho_tol")) and pp["rho_tol"] > 0):
        raise ConfigError(f"phaseB.ppo.rho_tol must be a number > 0 (write 1.0e-3), got {pp.get('rho_tol')!r}")
    if not (_number(pp.get("whiten_eps")) and pp["whiten_eps"] >= 0):
        raise ConfigError(f"phaseB.ppo.whiten_eps must be a number >= 0 (write 1.0e-8), got {pp.get('whiten_eps')!r}")
    cc = section("critic")
    if not (isinstance(cc.get("selection"), str) and cc["selection"]):
        raise ConfigError("phaseB.critic.selection must be the path of the critic's selection.json")
    span(cc.get("window"), "phaseB.critic.window")
    if cc["window"][1] >= K:
        raise ConfigError(f"phaseB.critic.window {cc['window']} must end before phaseB.fork_step={K}")
    for key in ("head_lr_mult", "eps", "grad_clip"):
        if not (_number(cc.get(key)) and cc[key] > 0):
            raise ConfigError(f"phaseB.critic.{key} must be a number > 0, got {cc.get(key)!r}")
    if not (_number(cc.get("weight_decay")) and cc["weight_decay"] >= 0):
        raise ConfigError(f"phaseB.critic.weight_decay must be a number >= 0, got {cc.get('weight_decay')!r}")
    if not _number(cc.get("head_init_bias")):
        raise ConfigError(f"phaseB.critic.head_init_bias must be a number, got {cc.get('head_init_bias')!r}")
    betas = cc.get("betas")
    if not (isinstance(betas, list) and len(betas) == 2 and all(_number(b) and 0 <= b < 1 for b in betas)):
        raise ConfigError(f"phaseB.critic.betas must be two numbers in [0, 1), got {betas!r}")
    integer(cc, "warmup_steps", 0, "phaseB.critic")
    integer(cc, "micro_batch_tokens", 1, "phaseB.critic")
    integer(cc, "min_micro_batch_tokens", 1, "phaseB.critic")
    if cc["min_micro_batch_tokens"] > cc["micro_batch_tokens"]:
        raise ConfigError("phaseB.critic.min_micro_batch_tokens must be <= phaseB.critic.micro_batch_tokens")
    anchors = section("anchors")
    for key in ("probe_rel_tol", "v0_abs_tol"):
        if not (_number(anchors.get(key)) and anchors[key] > 0):
            raise ConfigError(f"phaseB.anchors.{key} must be a number > 0 (write 2.0e-2), got {anchors.get(key)!r}")
    heldout = section("critic_heldout")
    integer(heldout, "bootstrap_replicates", 1, "phaseB.critic_heldout")
    integer(heldout, "bootstrap_seed", 0, "phaseB.critic_heldout")
    final = section("final_eval")
    integer(final, "samples_per_prompt", 1, "phaseB.final_eval")
    sets = final.get("sets")
    if not (isinstance(sets, list) and sets and all(isinstance(s, str) and s for s in sets)
            and len(set(sets)) == len(sets)):
        raise ConfigError(f"phaseB.final_eval.sets must be a non-empty list of eval names, got {sets!r}")
    if not (isinstance(final.get("out_root"), str) and final["out_root"]):
        raise ConfigError("phaseB.final_eval.out_root must be a path")
    analysis = section("analysis")
    for key in ("ev_margin", "accuracy_margin"):
        if not (_number(analysis.get(key)) and analysis[key] >= 0):
            raise ConfigError(f"phaseB.analysis.{key} must be a number >= 0 (write 5.0e-2), got {analysis.get(key)!r}")
    if not isinstance(analysis.get("require_sign_agreement"), bool):
        raise ConfigError("phaseB.analysis.require_sign_agreement must be true or false")
    pilot = section("pilot")
    for key in ("steps", "min_steps"):
        integer(pilot, key, 1, "phaseB.pilot")
    if not (_number(pilot.get("margin")) and pilot["margin"] >= 0):
        raise ConfigError(f"phaseB.pilot.margin must be a number >= 0, got {pilot.get('margin')!r}")
    for key in ("gap_stop_floor", "gap_stop_factor"):
        if not (_number(pilot.get(key)) and pilot[key] > 0):
            raise ConfigError(f"phaseB.pilot.{key} must be a number > 0, got {pilot.get(key)!r}")


def phase_a_part(cfg: Mapping) -> dict:
    """The config without its phaseB section: what the trunk's Phase A config hash covers."""
    return {k: v for k, v in cfg.items() if k != "phaseB"}


def config_hash(cfg: Mapping) -> str:
    """Every setting that shapes a Phase B trajectory (all but OPERATIONAL_KEYS) + PROMPT_VERSION; Phase A's keys that
    are hashed only when set (train_opsd.HASHED_WHEN_SET) stay out at their defaults."""
    return train_opsd._hash_without(cfg, OPERATIONAL_KEYS)


def trunk_name(cfg: Mapping) -> str:
    """The Phase A run this branch forks: van-s<seed> (van-tthink-s<seed> with train.teacher_thinking)."""
    return train_opsd.run_name(phase_a_part(cfg))


def variant(cfg: Mapping) -> str | None:
    """b2-b4's variant: "switch" for phaseB.ramp_steps 1 (alpha = 1 from the first update), "ramp<R>" for R > 1; None
    for b1, which has no ramp."""
    pb = cfg["phaseB"]
    if pb["branch"] == "b1":
        return None
    return "switch" if pb["ramp_steps"] == 1 else f"ramp{pb['ramp_steps']}"


def run_name(cfg: Mapping) -> str:
    """b1-<trunk>, or <branch>-<variant>-<trunk>: e.g. b1-van-s0, b2-ramp10-van-s0, b2-switch-van-s0,
    b4-ramp10-van-tthink-s0. The run's directory (<out_root>/<name>, a pilot's <pilot_root>/<name>) and Hub path
    (phaseB/<name>)."""
    return "-".join(part for part in (cfg["phaseB"]["branch"], variant(cfg), trunk_name(cfg)) if part)


def plan_name(cfg: Mapping, branch: str, kind: str, seed: int) -> str:
    """run_name of a run of decision 5's plan (STAGE_PLAN): ``kind`` "ramp" (this config's ramp_steps) or "switch"."""
    ramp = 1 if kind == "switch" else cfg["phaseB"]["ramp_steps"]
    return run_name({**cfg, "phaseB": {**cfg["phaseB"], "branch": branch, "ramp_steps": ramp},
                     "train": {**cfg["train"], "seed": seed}})


def run_dir_for(cfg: Mapping, pilot: bool = False) -> Path:
    pb = cfg["phaseB"]
    return resolve_path(cfg.get("run_dir") or f"{pb['pilot_root'] if pilot else pb['out_root']}/{run_name(cfg)}")


def eval_steps(cfg: Mapping, n_steps: int) -> list[int]:
    """Policy steps evaluated: every eval_every steps after K, K + each of eval_always, and the last one."""
    pb = cfg["phaseB"]
    K = pb["fork_step"]
    out = {K + i for i in range(pb["eval_every"], n_steps + 1, pb["eval_every"])}
    out |= {K + a for a in pb["eval_always"] if a <= n_steps}
    return sorted(out | {K + n_steps})


def minibatch_seed(seed: int, step: int, epoch: int) -> int:
    """The prompt-grouped minibatch split of rollout step ``step``, epoch ``epoch``."""
    return derive_seed(seed, "phaseB", step, epoch)


def warmup_seed(seed: int, step: int) -> int:
    """B3's warm-up minibatch split of (warm-up) rollout step ``step``."""
    return derive_seed(seed, "phaseB", "warmup", step)


def files_sha256(paths: Sequence[Path]) -> str:
    """sha256 over the files' names and sha256s, in the given order."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(f"{path.name}\t{runmeta.file_sha256(path)}\n".encode())
    return digest.hexdigest()


def fork_state_sha256(fork_dir: Path) -> str:
    """The trunk's fork state as Phase B reads it (FORK_FILES: the adapter's weights and config, state.json), so it
    is the same on the trunk's machine and on one that pulled only those files."""
    return files_sha256([fork_dir / rel for rel in FORK_FILES])


def dir_size_gb(root: Path) -> float:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) / 1e9


# ------------------------------------------------------------------------------------------------ inputs


@dataclass
class Inputs:
    """What a branch starts from: the trunk's fork state and probe set, and (b2-b4) the critic's LR and weights."""

    trunk: str
    trunk_dir: Path
    fork_dir: Path
    fork_adapter_sha256: str
    fork_state_sha256: str
    trunk_meta: dict  # the trunk's run_meta.json, stage phaseA
    critic_lr: float | None = None
    critic_source: str | None = None  # "sideways" (b2) | "fresh" (b3, b4)
    critic_dir: Path | None = None  # b2's checkpoint
    critic_sha256: str | None = None
    critic_seed: int | None = None  # b3, b4: derive_seed(trunk seed, "critic", lr), as train_critic's
    selection_file: Path | None = None
    selection: dict | None = None
    # where the critic pipeline put this trunk's files at K (its held-out targets; b2-b4: the window's per-prompt
    # V(s_0), the sideways checkpoint), as train_critic names them
    critic_plan: train_critic.Plan | None = None

    @property
    def fork_adapter(self) -> Path:
        return self.fork_dir / checkpoint.ADAPTER_SUBDIR

    def critic_record(self) -> dict | None:
        if self.critic_source is None:
            return None
        return {"source": self.critic_source, "lr": self.critic_lr, "seed": self.critic_seed,
                "checkpoint": train_opsd._rel(self.critic_dir) if self.critic_dir else None,
                "sha256": self.critic_sha256,
                "selection_file": train_opsd._rel(self.selection_file) if self.selection_file else None,
                "selection": {k: (self.selection or {}).get(k) for k in ("selected_lr", "rule", "run", "window")}}

    def record(self) -> dict:
        return {"trunk": self.trunk, "trunk_dir": train_opsd._rel(self.trunk_dir),
                "fork_state": train_opsd._rel(self.fork_dir), "fork_adapter_sha256": self.fork_adapter_sha256,
                "fork_state_sha256": self.fork_state_sha256,
                "trunk_config_hash": (self.trunk_meta.get("phaseA") or {}).get("config_hash"),
                "trunk_git_commit": (self.trunk_meta.get("git") or {}).get("commit"), "critic": self.critic_record()}


def _pull(hub: train_critic.CriticHub | None, local: Path, root: Path, include: Sequence[str]) -> None:
    if hub is not None and hub.repo and include:
        hub.pull(local, root, list(include))


def check_trunk_config(cfg: Mapping, trunk_dir: Path, trunk_meta: Mapping) -> None:
    """The trunk was trained with this config's Phase A settings: its recorded Phase A config hash must equal the one
    of this config's Phase A part (config_hash_v1 for a run_meta written before hash_version 2, plus the settings that
    formula left out: train_opsd._v1_state_diffs). Phase B then samples the prompts, seeds and teacher the trunk
    would have."""
    recorded = trunk_meta.get("phaseA") or {}
    part = phase_a_part(cfg)
    if recorded.get("hash_version") is None:
        diffs = train_opsd._v1_state_diffs(trunk_dir, part, {"config_hash": recorded.get("config_hash")})
    else:
        ours = train_opsd.config_hash(part)
        diffs = [] if recorded.get("config_hash") == ours else [
            f"config_hash: the trunk recorded {recorded.get('config_hash')!r} (hash_version "
            f"{recorded.get('hash_version')}), this config's Phase A settings hash to {ours!r}"]
    if diffs:
        raise TrunkError(f"{trunk_dir} was trained with other Phase A settings than this config's: {'; '.join(diffs)}. "
                         "Phase B continues the trunk's prompts, pool, LoRA, sampling, seed and teacher: change the "
                         "train/lora/sampling settings back.")


def gather_inputs(cfg: Mapping, hub: train_critic.CriticHub | None = None) -> Inputs:
    """Locate (and pull from the Hub what is missing) the trunk's fork state, probe set and run_meta, and for b2-b4 the
    critic's selected LR (and b2's checkpoint); check that they belong to this config. Refuses what is missing."""
    pb, tc = cfg["phaseB"], cfg["train"]
    K, branch = pb["fork_step"], pb["branch"]
    trunk = trunk_name(cfg)
    trunk_root = resolve_path(pb["trunk_root"])
    trunk_dir = trunk_root / trunk
    fork_dir = trunk_dir / train_opsd.fork_name(K)
    wanted = {f"{fork_dir.name}/{rel}": fork_dir / rel for rel in FORK_FILES}
    wanted.update({train_opsd.PROBE_SET: trunk_dir / train_opsd.PROBE_SET,
                   runmeta.RUN_META: trunk_dir / runmeta.RUN_META})
    _pull(hub, trunk_dir, trunk_root, [rel for rel, path in wanted.items() if not path.is_file()])
    missing = [str(path) for path in wanted.values() if not path.is_file()]
    if missing:
        raise TrunkError(f"the trunk {trunk} lacks {missing} (pass --hf_repo to pull them from the Hub)")
    fork_meta = checkpoint.read_state_meta(fork_dir) or {}
    problems = [f"{key}: {fork_meta.get(key)!r}, expected {value!r}" for key, value in
                (("step", K), ("seed", tc["seed"]), ("arm", "van")) if fork_meta.get(key) != value]
    if problems:
        raise TrunkError(f"{fork_dir} is not the fork state of this run: {'; '.join(problems)}")
    trunk_meta = ((runmeta.read_run_meta(trunk_dir).get("stages") or {}).get(train_opsd.STAGE)) or {}
    check_trunk_config(cfg, trunk_dir, trunk_meta)
    inputs = Inputs(trunk=trunk, trunk_dir=trunk_dir, fork_dir=fork_dir,
                    fork_adapter_sha256=rollout.adapter_sha256(fork_dir / checkpoint.ADAPTER_SUBDIR),
                    fork_state_sha256=fork_state_sha256(fork_dir), trunk_meta=dict(trunk_meta))
    cc = pb["critic"]
    critic_root = resolve_path(pb["critic_root"])
    # where the critic pipeline put this trunk's files at K: every branch reads its held-out targets (anchors 4, 5)
    inputs.critic_plan = train_critic.Plan(run=trunk, window=tuple(cc["window"]), k=K, lrs=[], smoke=False,
                                           heldout_prompts=None, heldout_samples=0, trunk_dir=trunk_dir,
                                           out_dir=critic_root / trunk)
    if branch not in PPO_BRANCHES:
        return inputs
    selection_file = resolve_path(cc["selection"])
    if not selection_file.is_file():
        with contextlib.suppress(ValueError):  # a selection file outside critic_root has no Hub path to pull
            _pull(hub, selection_file.parent, critic_root, [selection_file.name])
    if not selection_file.is_file():
        raise TrunkError(f"refusing to start {branch}: the critic's LR selection {selection_file} is missing (the "
                         "critic pipeline writes it; pass --hf_repo to pull it)")
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    lr = float(selection["selected_lr"])
    plan = inputs.critic_plan = dataclasses.replace(inputs.critic_plan, lrs=[lr])
    inputs.critic_lr, inputs.selection_file, inputs.selection = lr, selection_file, dict(selection)
    if branch == SIDEWAYS:
        ckpt = plan.lr_dir(lr) / train_critic.CHECKPOINTS / step_name(K)
        files = [ckpt / checkpoint.ADAPTER_WEIGHTS, ckpt / ADAPTER_CONFIG, ckpt / HEAD_WEIGHTS, ckpt / HEAD_CONFIG]
        if not all(f.is_file() for f in files):
            _pull(hub, ckpt, critic_root, ["**"])
        if not all(f.is_file() for f in files):
            raise TrunkError(f"refusing to start b2: the sideways critic's checkpoint {ckpt} is missing (pass "
                             "--hf_repo to pull it)")
        inputs.critic_source, inputs.critic_dir, inputs.critic_sha256 = "sideways", ckpt, files_sha256(files)
    else:
        inputs.critic_source, inputs.critic_seed = "fresh", train_critic.lr_seed(tc["seed"], lr)
    return inputs


def adapter_differences(a: Path, b: Path) -> list[str]:
    """The tensors in which two adapter directories' weights files differ (names, dtype, shape or values): empty when
    they hold the same tensors, whatever else (metadata) the files hold."""
    from safetensors.torch import load_file

    return _differences(load_file(str(a / checkpoint.ADAPTER_WEIGHTS)), load_file(str(b / checkpoint.ADAPTER_WEIGHTS)))


def trunk_probe_D(inputs: Inputs, K: int, hub: train_critic.CriticHub | None = None) -> tuple[float, Path]:
    """The probe_D the trunk recorded for pi_K: its metrics.jsonl row with rollout_step == K (pulled if missing)."""
    path = inputs.trunk_dir / train_opsd.METRICS
    if not path.is_file():
        _pull(hub, inputs.trunk_dir, inputs.trunk_dir.parent, [train_opsd.METRICS])
    if not path.is_file():
        raise TrunkError(f"anchor 1 needs the trunk's {path}, which is missing (pass --hf_repo to pull it)")
    rows = [r for r in read_rows(path) if r.get("rollout_step") == K]
    value = rows[-1].get("probe_D") if rows else None
    if value is None:
        raise TrunkError(f"{path} has no probe_D in its row with rollout_step {K} (the trunk's pi_K): anchor 1 cannot "
                         "check the policy")
    return float(value), path


def locate_heldout(inputs: Inputs, hub: train_critic.CriticHub | None = None) -> Path:
    """The critic pipeline's held-out targets at K, <critic_root>/<trunk>/heldout_p<K>.parquet, pulled if missing."""
    plan = inputs.critic_plan
    path = plan.heldout_path
    if not path.is_file():
        _pull(hub, plan.out_dir, plan.out_dir.parent, [path.name])
    if not path.is_file():
        raise TrunkError(f"the critic's held-out targets {path} are missing (the critic pipeline writes them; pass "
                         "--hf_repo to pull them)")
    return path


def first_difference(stored: Sequence[int], rendered: Sequence[int], tokenizer, window: int = 8) -> dict:
    """Where two token-id lists first differ, with the decoded tokens around that position in each."""
    stored, rendered = list(stored), list(rendered)
    i = next((k for k, (a, b) in enumerate(zip(stored, rendered)) if a != b), min(len(stored), len(rendered)))
    lo = max(0, i - window)
    return {"position": i, "stored_len": len(stored), "rendered_len": len(rendered),
            "stored": tokenizer.decode(stored[lo:i + window]), "rendered": tokenizer.decode(rendered[lo:i + window])}


def heldout_targets(cfg: Mapping, inputs: Inputs, hub: train_critic.CriticHub | None = None) -> dict:
    """The critic pipeline's held-out targets at K (<critic_root>/<trunk>/heldout_p<K>.parquet: n samples of each
    critic_heldout prompt of train.heldout_file), as train_critic.load_heldout gives them (ids, prompt_ids, p_hat_k,
    sources, levels, n_samples), plus the file's path and sha256 and the adapter that sampled it. Refuses (TrunkError)
    targets that are not pi_K's: every row's adapter_id must be one sha256, that of the trunk's adapters/step_00K0
    weights file (the adapter the pipeline sampled with), whose tensors must equal the fork adapter's; and every
    prompt must have exactly sample_idx 0..n-1, n >= 2."""
    import pyarrow.parquet as pq

    plan = inputs.critic_plan
    path = locate_heldout(inputs, hub)
    rows = pq.read_table(path, columns=["prompt_id", "sample_idx", "adapter_id"]).to_pylist()
    shas = sorted({str(r.get("adapter_id")) for r in rows})
    if len(shas) != 1:
        raise TrunkError(f"{path}: its rows carry {len(shas)} adapter_id values {shas[:3]}; the held-out targets are "
                         "pi_K's samples, all from one adapter")
    adapter = plan.adapter_dir
    if not (adapter / checkpoint.ADAPTER_WEIGHTS).is_file():
        _pull(hub, inputs.trunk_dir, inputs.trunk_dir.parent,
              [f"{adapter.relative_to(inputs.trunk_dir).as_posix()}/**"])
    if not (adapter / checkpoint.ADAPTER_WEIGHTS).is_file():
        raise TrunkError(f"the trunk's {adapter}, which sampled {path.name}, is missing (pass --hf_repo to pull it)")
    sha = rollout.adapter_sha256(adapter)
    if shas[0] != sha:
        raise TrunkError(f"{path} was sampled by the adapter with sha256 {shas[0]}, not by the trunk's {adapter} "
                         f"(sha256 {sha}): these are not pi_K's held-out targets")
    diffs = adapter_differences(adapter, inputs.fork_adapter)
    if diffs:
        raise TrunkError(f"the trunk's {adapter}, which sampled {path.name}, does not hold the fork adapter's tensors "
                         f"({inputs.fork_adapter}; {len(diffs)} differ: {diffs[:3]}): not pi_K's held-out targets")
    records = train_critic.heldout_records({**cfg, "critic": {"heldout_file": cfg["train"]["heldout_file"]}})
    sizes = sorted(set(Counter(r["prompt_id"] for r in rows).values()))
    n = sizes[0] if len(sizes) == 1 else 0
    if n < 2:
        problems = [f"{sizes} samples per prompt: one number >= 2 expected (p_hat_K and the noise ceiling need it)"]
    else:
        problems = train_critic.heldout_row_problems(rows, [r["id"] for r in records], n, {r["id"] for r in records},
                                                     sha)
    if problems:
        raise TrunkError(f"{path} is not the critic pipeline's held-out targets for the critic_heldout prompts of "
                         f"{cfg['train']['heldout_file']}: {'; '.join(problems)}")
    h = train_critic.load_heldout(dataclasses.replace(plan, heldout_samples=n), records)
    h.update(path=path, sha256=runmeta.file_sha256(path), adapter_id=sha)
    return h


def recorded_v0(inputs: Inputs, hub: train_critic.CriticHub | None = None) -> tuple[dict[str, float], Path]:
    """The sideways critic's V(s_0) per held-out prompt as the critic pipeline recorded it on the A100 for its
    selected critic (<window dir>/critic_eval_prompts.parquet, v0), pulled if missing."""
    import pyarrow.parquet as pq

    plan = inputs.critic_plan
    path = plan.window_dir / train_critic.CRITIC_EVAL_PROMPTS
    if not path.is_file():
        _pull(hub, plan.window_dir, plan.out_dir.parent, [path.name])
    if not path.is_file():
        raise TrunkError(f"anchor 3 needs the critic pipeline's {path}, which is missing (pass --hf_repo to pull it)")
    rows = pq.read_table(path, columns=["prompt_id", "v0"]).to_pylist()
    return {r["prompt_id"]: float(r["v0"]) for r in rows}, path


def heldout_k_schema():
    import pyarrow as pa

    return pa.schema([("prompt_id", pa.string()), ("source", pa.string()), ("level", pa.int64()),
                      ("p_hat_k", pa.float64()), ("v0", pa.float64())])


# ---------------------------------------------------------------------------------------------------- Hub


class PhaseBHub(train_opsd.Hub):
    """train_opsd.Hub (pushes through scripts/hub_sync.py) plus what Phase B adds: which of the run's files the Hub
    holds (hub_sync.py exists), and after --restart_from_k a first push that deletes the run's remote files ("--delete
    '**'" in the same commit as the upload), so stale steps never mix with new ones."""

    def __init__(self, repo: str | None, run_dir: Path, path_in_repo: str):
        super().__init__(repo, run_dir, path_in_repo)
        self.wipe = False  # the next push deletes every remote file of the run that it does not upload

    def _call(self, action: str, *extra: str) -> int:
        wipe = action == "push" and self.wipe
        code = super()._call(action, *extra, *(("--delete", "**") if wipe else ()))
        if wipe and code == 0:
            self.wipe = False
        return code

    def _output(self, action: str, *extra: str) -> tuple[int, str, str]:
        """hub_sync.py ``action`` with its output: (exit code, stdout, stderr)."""
        cmd = [sys.executable, str(repo_root() / "scripts" / "hub_sync.py"), action, "--repo", self.repo, *extra]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return proc.returncode, proc.stdout, proc.stderr

    def remote_files(self, files: Sequence[str]) -> dict[str, bool]:
        """{file: whether the Hub holds <path_in_repo>/<file>}; HubCopyError when the Hub cannot be read."""
        args = ["--path", self.path_in_repo]
        for f in files:
            args += ["--file", f]
        code, out, err = self._output("exists", *args)
        lines = out.strip().splitlines()
        if code != 0 or not lines:
            raise HubCopyError(f"--hf_repo {self.repo}: cannot check whether the Hub holds {self.path_in_repo} "
                               f"({err.strip()[-500:] or 'no answer'}); refusing a fresh start that could push over "
                               "a run there")
        return {f: bool(v) for f, v in json.loads(lines[-1]).items()}


def pull_command(repo: str, run_dir: Path, path_in_repo: str) -> str:
    """The scripts/hub_sync.py pull command that restores ``run_dir`` from <repo>:<path_in_repo>."""
    parts = Path(path_in_repo).parts
    if tuple(run_dir.parts[-len(parts):]) == parts:
        dest = train_opsd._rel(run_dir.parents[len(parts) - 1])
        return f"python scripts/hub_sync.py pull --repo {repo} --path {path_in_repo} --dest {dest}"
    return (f"python scripts/hub_sync.py pull --repo {repo} --path {path_in_repo} --dest DIR  (then move "
            f"DIR/{path_in_repo} to {train_opsd._rel(run_dir)})")


def check_hub_copy(hub: PhaseBHub, run_dir: Path, name: str, restart: bool) -> dict | None:
    """--hf_repo, a fresh start (no local resume state): the Hub must not hold this run already (REMOTE_MARKERS: its
    resume state or metrics), or the new steps would be pushed over (and mixed with) the old ones. Refused
    (HubCopyError, exit 2) with the pull command that restores the run dir, so a rerun resumes; ``restart``
    (--restart_from_k) starts over anyway, and the first push deletes the run's remote files. Returns what was found."""
    if not hub.repo:
        return None
    held = hub.remote_files(REMOTE_MARKERS)
    found = [f for f in REMOTE_MARKERS if held.get(f)]
    out = {"remote_files": found, "restart_from_k": restart}
    if not found:
        return out
    if restart:
        hub.wipe = True
        logger.warning("--restart_from_k: the Hub holds %s of %s; starting over from K, and the first push deletes "
                       "the run's remote files", found, hub.path_in_repo)
        return out
    where = f"{hub.repo}:{hub.path_in_repo}"
    cmd = pull_command(hub.repo, run_dir, hub.path_in_repo)
    if held.get(REMOTE_MARKERS[0]):
        raise HubCopyError(f"refusing a fresh start of {name}: the Hub already holds this run ({where}: {found}), and "
                           f"a fresh start would push new steps over it. To continue it, restore the run directory and "
                           f"rerun this command, which then resumes:\n  {cmd}\nTo start over from K instead, rerun "
                           "with --restart_from_k: its first push deletes the run's remote files.")
    raise HubCopyError(f"refusing a fresh start of {name}: the Hub already holds outputs of this run ({where}: "
                       f"{found}) but no resume state, so there is nothing to resume from. Rerun with --restart_from_k "
                       f"to start over from K (its first push deletes the run's remote files). To look at them "
                       f"first:\n  {cmd}")


# ------------------------------------------------------------------------------------------------- model


@contextlib.contextmanager
def with_adapter(model, name: str) -> Iterator[None]:
    """Adapter ``name`` active inside the block, the previous one after it; requires_grad left as it was (PEFT's
    set_adapter would freeze every other adapter). Run a training forward and its backward inside the same block."""
    previous = _active_adapter(model)
    if previous == name:
        yield
        return
    flags = _lora_flags(model)
    model.set_adapter(name)
    _restore_flags(flags)
    try:
        yield
    finally:
        model.set_adapter(previous)
        _restore_flags(flags)


def adapter_parameters(model, name: str) -> list[torch.nn.Parameter]:
    wanted = set(checkpoint.adapter_parameter_names(model, name))
    return [p for n, p in model.named_parameters() if n in wanted]


def build_model(cfg: Mapping, inputs: Inputs, device: str) -> tuple[object, ValueModel | None]:
    """The frozen base with the policy adapter "default" (the fork's weights), a frozen copy of them ("pi_K") and,
    for b2-b4, the critic (b2: the sideways checkpoint; b3, b4: fresh, seeded, head bias head_init_bias)."""
    pb = cfg["phaseB"]
    model = train_opsd.build_policy(cfg, device)  # base + "default" (seeded, B = 0), gradient checkpointing
    checkpoint.load_adapter_weights(model, inputs.fork_adapter, POLICY)
    flags = _lora_flags(model)
    model.add_adapter(REF, train_opsd.lora_config(cfg))
    _restore_flags(flags)
    dtype = getattr(torch, cfg["lora"]["param_dtype"])
    for p in adapter_parameters(model, REF):
        p.data = p.data.to(dtype)  # the policy's dtype: pi_K's logits are then exactly the fork policy's
        p.requires_grad_(False)
    checkpoint.load_adapter_weights(model, inputs.fork_adapter, REF)
    vm = None
    if pb["branch"] in PPO_BRANCHES:
        gc = bool(cfg["train"]["gradient_checkpointing"])
        if inputs.critic_source == "sideways":
            vm = ValueModel.from_dir(model, inputs.critic_dir, gradient_checkpointing=gc)
        else:
            vm = ValueModel.create(model, train_opsd.lora_config(cfg), seed=inputs.critic_seed,
                                   head_bias=pb["critic"]["head_init_bias"], gradient_checkpointing=gc)
    policy = adapter_parameters(model, POLICY)
    if not policy or not all(p.requires_grad and p.dtype == dtype for p in policy):
        raise RuntimeError("the policy adapter must be trainable and in lora.param_dtype")
    if any(p.requires_grad for p in adapter_parameters(model, REF)):
        raise RuntimeError(f"the reference adapter {REF!r} must be frozen")
    if _active_adapter(model) != POLICY:
        raise RuntimeError(f"the active adapter must be the policy's ({POLICY!r}), got {_active_adapter(model)!r}")
    return model, vm


# ------------------------------------------------------------------------------------------------ outputs


def rollout_schema():
    """Phase A's rollout schema plus branch, alpha (the batch's ramp weight; null for b1 and B3's warm-up), and per
    token old_logprob (log pi_theta before the update, the training model's), value (V(s_t), before the step's critic
    updates) and advantage (whitened GAE). D is in Phase A's columns where it was computed (b1; alpha < 1)."""
    import pyarrow as pa

    floats = pa.list_(pa.float32())
    return pa.schema([*train_opsd.rollout_schema(), ("branch", pa.string()), ("alpha", pa.float32()),
                      ("old_logprob", floats), ("value", floats), ("advantage", floats)])


def _floats(values) -> list[float] | None:
    return None if values is None else [float(v) for v in values]


def rollout_rows(items: Sequence[Mapping], *, arm: str, seed: int, s: int, branch: str, alpha: float | None,
                 adapter_id: str, temperature: float) -> list[dict]:
    return [{
        "arm": arm, "seed": seed, "step": s, "prompt_id": it["prompt_id"], "sample_idx": it["sample_idx"],
        "source": it["source"], "level": it["level"], "rollout_seed": it["rollout_seed"],
        "student_prompt_ids": it["student_prompt_ids"], "completion_token_ids": it["completion_token_ids"],
        "completion_len": len(it["completion_token_ids"]), "finish_reason": it["finish_reason"],
        "truncated": it["truncated"], "reward": it["reward"], "grade_status": it["grade_status"], "text": it["text"],
        "temperature": temperature, "sampler_logprobs": it["sampler_logprobs"],
        "student_logprob_sampled": _floats(it.get("logp_s")), "teacher_logprob_sampled": _floats(it.get("logp_t")),
        "D": _floats(it.get("D")), "adapter_id": adapter_id, "branch": branch, "alpha": alpha,
        "old_logprob": _floats(it.get("old_logprob")), "value": _floats(it.get("value")),
        "advantage": _floats(it.get("advantage")),
    } for it in items]


def batch_stats(items: Sequence[Mapping]) -> dict:
    """Reward, truncation, length and sampler-gap numbers of a batch (summarize_step without the D statistics)."""
    finished = [it for it in items if not it["truncated"]]
    gap = train_opsd._concat(items, "sampler_logprobs") - train_opsd._concat(items, "logp_s")
    return {"reward_mean": float(np.mean([it["reward"] for it in items])) if items else None,
            "truncation_rate": float(np.mean([it["truncated"] for it in items])) if items else None,
            "finished_accuracy": float(np.mean([it["reward"] for it in finished])) if finished else None,
            "mean_completion_len": float(np.mean([len(it["completion_token_ids"]) for it in items])) if items else None,
            "n_tokens": int(sum(len(it["completion_token_ids"]) for it in items)), "n_sequences": len(items),
            "sampler_gap": float(np.abs(gap).mean()) if gap.size else None,
            "sampler_gap_signed": float(gap.mean()) if gap.size else None}


def reset_after(run_dir: Path, step: int, fresh: bool) -> None:
    """Remove the outputs of every step a (re)start redoes: metrics rows after policy step ``step``, the rollouts of
    rollout steps >= ``step``, adapters, critic checkpoints and eval outputs after it, evals rows after it (all of them
    on a fresh start, which also drops B3's warm-up outputs)."""
    train_opsd.keep_rows(run_dir / train_opsd.METRICS, lambda r: r.get("step", 0) <= step)
    train_opsd.keep_rows(run_dir / train_opsd.TOP_TOKENS, lambda r: r.get("step", 0) <= step)
    train_opsd.keep_rows(run_dir / train_opsd.EVALS, lambda r: not fresh and r.get("step", 0) <= step)

    def index(path: Path) -> int | None:
        match = train_opsd._INDEXED_RE.fullmatch(path.name)
        return int(match.group(1)) if match else None

    for path in (run_dir / train_opsd.ROLLOUTS_DIR).glob("step_*"):
        if (i := index(path)) is not None and i >= step:
            path.unlink()
    for parent in (train_opsd.ADAPTERS_DIR, CRITICS_DIR, train_opsd.EVAL_DIR):
        for path in (run_dir / parent).glob("step_*"):
            if (i := index(path)) is not None and i > step:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
    if fresh:
        shutil.rmtree(run_dir / WARMUP_DIR, ignore_errors=True)


def check_run_dir(run_dir: Path, cfg: Mapping) -> None:
    """A Phase B run directory holds one branch and variant (ramp_steps) of one trunk seed: refuse one whose run_meta
    names another."""
    stage = (runmeta.read_run_meta(run_dir).get("stages") or {}).get(STAGE)
    if not stage:
        return
    prev = stage.get(STAGE) or {}
    now = {"branch": cfg["phaseB"]["branch"], "seed": cfg["train"]["seed"], "trunk": trunk_name(cfg),
           "ramp_steps": cfg["phaseB"]["ramp_steps"]}
    then = {key: prev.get(key) for key in now}
    if then != now:
        raise ResumeError(f"{run_dir} holds Phase B branch {then['branch']} (ramp_steps {then['ramp_steps']}) of trunk "
                          f"{then['trunk']} (seed {then['seed']}); refusing to write branch {now['branch']} "
                          f"(ramp_steps {now['ramp_steps']}) of {now['trunk']} (seed {now['seed']}) into it. Use "
                          "another run_dir.")


def resume_point(run_dir: Path, cfg: Mapping, *, chash: str, inputs: Inputs, pool_stats: Mapping,
                 git: Mapping | None) -> dict | None:
    """The resume state's meta, or None without one. Raises ResumeError for an unstable run (a non-finite stop: never
    resumed), or if it is not this run's: branch, variant (ramp_steps), seed, trunk, fork state, critic LR, source and
    weights, pool and config hash must match; the checkout rules are Phase A's. A resume/ that holds files but no
    state.json (written last) is incomplete: refused, never taken for a fresh start. PhaseB.restore refuses a state
    missing one of its parts."""
    path = run_dir / train_opsd.RESUME_DIR
    meta = checkpoint.read_state_meta(path)
    if meta is None:
        if path.is_dir() and any(path.iterdir()):
            raise ResumeError(f"refusing to resume from {path}: it has no {STATE_FILE}, which a complete state writes "
                              f"last. Delete {path.name}/ to start the branch over from K.")
        return None
    unstable = meta.get("unstable")
    if unstable:
        policy = unstable.get("policy") or {}
        raise ResumeError(f"refusing to resume from {path}: the run stopped for {unstable.get('reason')} at policy "
                          f"step {unstable.get('step')} (a non-finite loss, gradient norm, value or advantage). Such a "
                          f"run is unstable and never resumed (v1.5): its last policy, {policy.get('path')} (after "
                          f"{unstable.get('state_step')} updates), enters the analysis carried forward "
                          "(scripts/eval_final.py). To run this branch again from K, use another run_dir.")
    critic = inputs.critic_record() or {}
    expected = {"branch": cfg["phaseB"]["branch"], "ramp_steps": cfg["phaseB"]["ramp_steps"],
                "seed": cfg["train"]["seed"], "trunk": inputs.trunk,
                "fork_step": cfg["phaseB"]["fork_step"], "fork_adapter_sha256": inputs.fork_adapter_sha256,
                "fork_state_sha256": inputs.fork_state_sha256,
                "critic_lr": critic.get("lr"), "critic_source": critic.get("source"),
                "critic_sha256": critic.get("sha256"), "pool_fingerprint": pool_stats["fingerprint"],
                "hash_version": HASH_VERSION, "config_hash": chash}
    diffs = [f"{key}: saved {meta.get(key)!r}, now {value!r}" for key, value in expected.items()
             if meta.get(key) != value]
    if diffs:
        raise ResumeError(f"refusing to resume from {run_dir / train_opsd.RESUME_DIR}: {'; '.join(diffs)}. A resume "
                          "continues the same branch and variant of the same trunk with the same critic and every "
                          "setting outside train_ppo.OPERATIONAL_KEYS. Use a new run_dir, or delete resume/ to start "
                          "over.")
    train_opsd.check_state_checkout(meta, git, run_dir / train_opsd.RESUME_DIR)
    return meta


def push_plan(step: int, last: int, cfg: Mapping) -> tuple[bool, bool]:
    """(push now, include resume/): Phase A's schedule (hub.push_every, hub.push_resume_every) and the last step."""
    hub = cfg["hub"]
    with_resume = step % hub["push_resume_every"] == 0 or step == last
    return step % hub["push_every"] == 0 or with_resume, with_resume


def grad_norm(params: Sequence[torch.Tensor]) -> float:
    """The global norm of the parameters' gradients (what clip_grad_norm_ measures), without clipping."""
    return float(torch.nn.utils.clip_grad_norm_(params, float("inf")))


def _cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _differences(a, b, where: str = "") -> list[str]:
    """The paths at which two nested states (tensors, arrays, mappings, sequences, scalars) are not equal."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        same = (torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a.cpu(), b.cpu()))
        return [] if same else [where or "tensor"]
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        same = isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
        return [] if same else [where or "array"]
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a) != set(b):
            return [f"{where}: keys {sorted(map(str, set(a) ^ set(b)))[:5]}"]
        return [d for k in a for d in _differences(a[k], b[k], f"{where}.{k}" if where else str(k))]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{where}: {len(a)} entries, then {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differences(x, y, f"{where}[{i}]")]
    both_nan = isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)
    return [] if a == b or both_nan else [where or "value"]


# ----------------------------------------------------------------------------------------------- trainer


class PhaseB(train_opsd.Trainer):
    """One Phase B branch of one trunk: Phase A's Trainer (sampling, encoding, OPSD pass and update, probes, evals)
    with the policy adapter's own optimizer, a frozen pi_K, the critic (b2-b4) and the PPO step."""

    def __init__(self, cfg: Mapping, run_dir: Path, *, llm, tokenizer, grader, model, vm: ValueModel | None,
                 inputs: Inputs, pool: Sequence[Mapping], pool_stats: Mapping, chash: str, hub: train_opsd.Hub,
                 git: Mapping | None, probe_rows: Sequence[Mapping] | None, n_steps: int, meta: dict,
                 pilot: bool = False, pull_hub: train_critic.CriticHub | None = None):
        import pyarrow.parquet as pq

        super().__init__(cfg, run_dir, llm=llm, tokenizer=tokenizer, grader=grader, model=model, pool=pool,
                         pool_stats=pool_stats, chash=chash, hub=hub, git=git, probe_rows=probe_rows)
        self.pb, self.pp, self.cc = cfg["phaseB"], cfg["phaseB"]["ppo"], cfg["phaseB"]["critic"]
        # Phase A's non-finite guard (opsd_update stops on a non-finite loss or gradient norm while stop_rise is set)
        # is always on in Phase B, so b1's NaN is a terminal stop (v1.5). Nothing in Phase B applies the probe-rise
        # rule (train.stop_on_probe_rise is refused; only Trainer.step, never called here, reads the threshold), and
        # PPO's own guards do not read it. Never written to JSON: run_meta records phaseB.non_finite_guard instead.
        self.stop_rise = math.inf
        self.branch, self.K, self.n_steps = self.pb["branch"], self.pb["fork_step"], n_steps
        self.ramp_steps, self.variant = self.pb["ramp_steps"], variant(cfg)
        self.last = self.K + n_steps
        self.inputs, self.vm, self.meta, self.pilot = inputs, vm, meta, pilot
        self.pull_hub = pull_hub  # pulls the trunk's and the critic's files that the anchors and H2 read
        self.save_adapters = [POLICY]  # vLLM, adapters/ and resume/ get the policy alone
        self.params = adapter_parameters(model, POLICY)
        self.optimizer, self.scheduler = train_opsd.make_optimizer(cfg, self.params)
        self.budget = train_critic.TokenBudget(self.cc["micro_batch_tokens"], self.cc["min_micro_batch_tokens"])
        self.critic_optimizer = self.critic_scheduler = None
        if vm is not None:
            self.critic_optimizer, self.critic_scheduler = train_critic.make_optimizer({"critic": self.cc}, vm,
                                                                                         inputs.critic_lr)
        self.C: float | None = None  # the ramp constant C_b, measured on the first batch (never with the switch)
        self.C_info: dict | None = None
        self.warmup_done = self.branch != WARMUP
        # the run's rollouts so far (resume states carry them): B3's warm-up, and every completed step's, warm-up
        # included (Fig 2 charges B3 for its warm-up)
        self.warmup_rollouts = self.rollouts_total = 0
        self.probe_set = pq.read_table(inputs.trunk_dir / train_opsd.PROBE_SET).to_pylist()  # the trunk's
        self.eval_at = set() if pilot else set(eval_steps(cfg, n_steps))
        self.anchors: dict | None = None  # this session's check_anchors results (a fresh start)
        self.probe_rows = list(probe_rows) if probe_rows is not None else None  # the shared probe file (anchor 4)
        self.unstable: dict | None = None  # a non-finite stop: terminal, recorded in the resume state
        self.heldout_K: dict | None = None  # H2's summary, when this session measured it
        self._heldout: dict | None = None  # heldout_targets, loaded once
        self.totals.update(rollouts=0, warmup_rollouts=0)  # this session's

    # -- state

    def state_meta(self, step: int) -> dict:
        critic = self.inputs.critic_record() or {}
        return {"step": step, "branch": self.branch, "ramp_steps": self.ramp_steps, "ramp": self.variant,
                "seed": self.seed, "trunk": self.inputs.trunk,
                "fork_step": self.K, "fork_adapter_sha256": self.inputs.fork_adapter_sha256,
                "fork_state_sha256": self.inputs.fork_state_sha256,
                "critic_lr": critic.get("lr"), "critic_source": critic.get("source"),
                "critic_sha256": critic.get("sha256"), "pool_fingerprint": self.pool_stats["fingerprint"],
                "pool_fingerprint_v2": self.pool_stats.get("fingerprint_v2"), "config_hash": self.chash,
                "hash_version": HASH_VERSION, "C_b": self.C, "ramp_constant": self.C_info, "unstable": self.unstable,
                "warmup_done": self.warmup_done, "warmup_rollouts": self.warmup_rollouts,
                "rollouts_total": self.rollouts_total, "critic_micro_batch_tokens": self.budget.tokens,
                "critic_oom_halvings": self.budget.halvings, "prompt_version": prompts.PROMPT_VERSION,
                "git_commit": self.git.get("commit"), "git_dirty": self.git.get("dirty"), "saved_at": runmeta.now_iso()}

    def save_state(self, path: Path, step: int) -> None:
        """One atomic directory: the policy adapter, its optimizer and scheduler, the critic and its optimizer and
        scheduler (b2-b4), the RNG, and state.json (step, branch, C_b, ...), written last."""
        meta = self.state_meta(step)

        def write(tmp: Path) -> None:
            checkpoint.save_adapter(self.model, tmp / "policy", atomic=False, selected_adapters=[POLICY])
            torch.save(self.optimizer.state_dict(), tmp / "policy_optimizer.pt")
            torch.save(self.scheduler.state_dict(), tmp / "policy_scheduler.pt")
            if self.vm is not None:
                self.vm.save(tmp / "critic")
                torch.save(self.critic_optimizer.state_dict(), tmp / "critic_optimizer.pt")
                torch.save(self.critic_scheduler.state_dict(), tmp / "critic_scheduler.pt")
            torch.save(checkpoint.rng_state(), tmp / "rng.pt")
            (tmp / STATE_FILE).write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")

        checkpoint.write_dir_atomic(path, write)

    def restore(self, path: Path) -> dict:
        """Load a save_state directory; refuses one whose parts do not match this branch (a critic for b1, none for
        b2-b4, or a file missing: POLICY_PARTS, CRITIC_PARTS)."""
        meta = checkpoint.read_state_meta(path)
        if meta is None:
            raise FileNotFoundError(f"no complete Phase B state in {path}")
        wanted = POLICY_PARTS + (CRITIC_PARTS if self.vm is not None else ())
        missing = [p for p in wanted if not (path / p).is_file()]
        stray = [p for p in CRITIC_PARTS if self.vm is None and (path / p).exists()]
        if missing or stray:
            raise ResumeError(f"refusing to resume from {path}: its parts do not match branch {self.branch} "
                              f"(missing {missing}, unexpected {stray})")

        def load(name: str):
            return torch.load(path / name, map_location="cpu", weights_only=False)  # our own files

        checkpoint.load_adapter_weights(self.model, path / "policy", POLICY)
        self.optimizer.load_state_dict(load("policy_optimizer.pt"))
        self.scheduler.load_state_dict(load("policy_scheduler.pt"))
        if self.vm is not None:
            self.vm.load(path / "critic")
            self.critic_optimizer.load_state_dict(load("critic_optimizer.pt"))
            self.critic_scheduler.load_state_dict(load("critic_scheduler.pt"))
        checkpoint.set_rng_state(load("rng.pt"))
        self.C, self.C_info = meta.get("C_b"), meta.get("ramp_constant")
        self.warmup_done = bool(meta.get("warmup_done", self.branch != WARMUP))
        self.warmup_rollouts = int(meta.get("warmup_rollouts") or 0)
        self.rollouts_total = int(meta.get("rollouts_total") or 0)
        self.budget.tokens = int(meta.get("critic_micro_batch_tokens") or self.budget.tokens)
        self.budget.halvings = int(meta.get("critic_oom_halvings") or 0)
        for row in read_rows(self.run_dir / train_opsd.METRICS):
            if row.get("probe_D") is not None:
                self.probe_history[int(row["rollout_step"])] = float(row["probe_D"])
        logger.info("resumed %s from %s at policy step %d (C_b %s)", self.branch, path, meta["step"], self.C)
        return meta

    def snapshot(self) -> dict:
        """The state after s updates, in CPU memory while step s+1 updates: a stop restores it before saving, so the
        saved state is never a half-applied step."""
        snap = {"policy": [p.detach().to("cpu", copy=True) for p in self.params],
                "optimizer": _cpu(self.optimizer.state_dict()), "scheduler": copy.deepcopy(self.scheduler.state_dict()),
                "rng": checkpoint.rng_state()}
        if self.vm is not None:
            snap.update(critic=[p.detach().to("cpu", copy=True) for p in self.vm.parameters()],
                        critic_optimizer=_cpu(self.critic_optimizer.state_dict()),
                        critic_scheduler=copy.deepcopy(self.critic_scheduler.state_dict()))
        return snap

    def restore_snapshot(self, snap: Mapping) -> None:
        with torch.no_grad():
            for p, saved in zip(self.params, snap["policy"]):
                p.copy_(saved.to(p.device))
        self.optimizer.load_state_dict(snap["optimizer"])
        self.scheduler.load_state_dict(snap["scheduler"])
        if self.vm is not None:
            with torch.no_grad():
                for p, saved in zip(self.vm.parameters(), snap["critic"]):
                    p.copy_(saved.to(p.device))
            self.critic_optimizer.load_state_dict(snap["critic_optimizer"])
            self.critic_scheduler.load_state_dict(snap["critic_scheduler"])
        checkpoint.set_rng_state(snap["rng"])

    def record_meta(self, **fields) -> None:
        """Add fields to this run's phaseB block in run_meta.json now (C_b, warm-up, anchors, H2)."""
        self.meta.setdefault(STAGE, {}).update(fields)
        runmeta.write_stage_meta(self.run_dir, self.meta)

    def stop(self, s: int, items: Sequence[Mapping], probe: Mapping, info: Mapping, why: str,
             snap: Mapping | None = None, **fields) -> None:
        """Stop before an update (train_opsd.Trainer.stop_before_update), after putting back the state from before the
        step's first update when one was applied."""
        if snap is not None:
            self.restore_snapshot(snap)
        self.optimizer.zero_grad(set_to_none=True)
        if self.critic_optimizer is not None:
            self.critic_optimizer.zero_grad(set_to_none=True)
        self.stop_before_update(s, items, probe, 0, info, why, **fields)

    def stop_before_update(self, s: int, items: Sequence[Mapping], probe: Mapping, n_batches: int, info: Mapping,
                           why: str, **fields) -> None:
        """Phase A's stop (b1's guards call it directly), with the branch and variant in the metrics row. A stop for a
        non-finite reason (NON_FINITE_REASONS) is terminal (v1.5): the policy it saves, the state after s updates, is
        also saved as adapters/step_<s> when that is missing, its path and sha256 go into the stop's info (the metrics
        row's early_stop, run_meta), and the resume state records the stop, so resume_point refuses the run."""
        if info.get("reason") in NON_FINITE_REASONS:
            path = self.run_dir / train_opsd.ADAPTERS_DIR / step_name(s)
            if not (path / checkpoint.ADAPTER_WEIGHTS).is_file():
                checkpoint.save_adapter(self.model, path, selected_adapters=[POLICY])
            info = {**info, "policy": {"path": train_opsd._rel(path, self.run_dir), "step": s,
                                       "sha256": rollout.adapter_sha256(path)}}
            self.unstable = {"reason": info["reason"], "step": info.get("step"), "state_step": s,
                             "policy": info["policy"]}
        super().stop_before_update(s, items, probe, n_batches, info, why,
                                   **{"branch": self.branch, "ramp": self.variant, **fields})

    # -- the start: anchors and H2

    def heldout(self) -> dict:
        """The critic pipeline's held-out targets at K (heldout_targets: checked to be pi_K's), loaded once."""
        if self._heldout is None:
            self._heldout = heldout_targets(self.cfg, self.inputs, self.pull_hub)
        return self._heldout

    def anchor_probe_D(self, tol: float) -> dict:
        """Anchor 1, the policy is the trunk's pi_K: its probe_D on the trunk's probe set (train_opsd.mean_kl with this
        run's micro-batch and chunk settings) against the probe_D the trunk recorded at rollout step K."""
        recorded, source = trunk_probe_D(self.inputs, self.K, self.pull_hub)
        measured = self.mean_kl(self.probe_set, "probe_D")
        rel = abs(measured - recorded) / recorded if measured is not None and recorded > 0 else None
        ok = rel is not None and math.isfinite(rel) and rel <= tol
        out = {"ok": ok, "measured": measured, "recorded": recorded, "rel_diff": rel, "tol": tol,
               "rollout_step": self.K, "n_rollouts": len(self.probe_set), "recorded_in": train_opsd._rel(source)}
        if not ok:
            out["error"] = (f"anchor 1 (the policy is the trunk's pi_K) failed: the policy's probe_D on the trunk's "
                            f"probe set is {measured}, the trunk recorded {recorded} at rollout step {self.K} "
                            f"({source}): a relative gap of {rel} > phaseB.anchors.probe_rel_tol = {tol}. Loading the "
                            "base model "
                            "instead shows up as a gap of ~60%; if the platform's numerics alone explain it, raise "
                            "phaseB.anchors.probe_rel_tol")
        return out

    def anchor_vllm_adapter(self) -> dict:
        """Anchor 2, vLLM gets exactly the fork: the policy saved for vLLM (adapter_current/, the policy alone, as every
        step saves it) holds the fork adapter's tensors: the same names, torch.equal on each (tensors, not the file's
        sha256: PEFT versions may write other metadata)."""
        path = checkpoint.save_adapter(self.model, self.run_dir / train_opsd.ADAPTER_CURRENT, atomic=False,
                                       selected_adapters=self.save_adapters)
        diffs = adapter_differences(path, self.inputs.fork_adapter)
        out = {"ok": not diffs, "path": train_opsd.ADAPTER_CURRENT, "sha256": rollout.adapter_sha256(path),
               "fork_adapter": train_opsd._rel(self.inputs.fork_adapter), "n_tensors": len(self.params),
               "n_differences": len(diffs), "differences": diffs[:10]}
        if diffs:
            out["error"] = (f"anchor 2 (vLLM gets exactly the fork) failed: the adapter saved for vLLM ({path}) and "
                            f"the fork adapter ({self.inputs.fork_adapter}) differ in {len(diffs)} tensors: "
                            f"{diffs[:5]}")
        return out

    def anchor_sideways_critic(self, tol: float) -> dict:
        """Anchor 3 (b2), the critic is the sideways critic: V(s_0) on the critic pipeline's held-out prompts
        (train_critic.predict_states) against the values that pipeline recorded on the A100 for its selected critic
        (critic_eval_prompts.parquet's v0), prompt by prompt."""
        h = self.heldout()
        reference, source = recorded_v0(self.inputs, self.pull_hub)
        out = {"ok": False, "tol": tol, "n_prompts": len(h["ids"]), "reference": train_opsd._rel(source),
               "checkpoint": train_opsd._rel(self.inputs.critic_dir)}
        if set(reference) != set(h["ids"]):
            out["error"] = (f"anchor 3 (b2's critic is the sideways critic): {source} holds V(s_0) of "
                            f"{len(reference)} prompts, the held-out targets have {len(h['ids'])} others")
            return out
        v0 = train_critic.predict_states(self.vm, h["prompt_ids"], self.budget)
        diffs = np.abs(v0 - np.array([reference[i] for i in h["ids"]], dtype=np.float64))
        worst = int(np.argmax(np.nan_to_num(diffs, nan=np.inf)))
        out.update(ok=bool(diffs.max() <= tol), max_abs_diff=float(diffs.max()), mean_abs_diff=float(diffs.mean()),
                   worst_prompt=h["ids"][worst], worst_v0=float(v0[worst]), worst_reference=reference[h["ids"][worst]])
        if not out["ok"]:
            out["error"] = (f"anchor 3 (b2's critic is the sideways critic) failed: V(s_0) of {self.inputs.critic_dir} "
                            f"on the {len(v0)} held-out prompts is up to {out['max_abs_diff']:.4g} from the values the "
                            f"critic pipeline recorded ({source}; {h['ids'][worst]}: {v0[worst]:.4g} vs "
                            f"{reference[h['ids'][worst]]:.4g}) > phaseB.anchors.v0_abs_tol = {tol}")
        return out

    def anchor_rendering(self, heldout_rows: Sequence[Mapping], by_id: Mapping[str, Mapping]) -> dict:
        """Anchor 4, the prompts render as on the A100: with this run's tokenizer and prompts.encode, thinking off,
        exactly as train_critic.generate_heldout rendered them, the student prompt of each held-out prompt (one per
        prompt), and as scripts/build_probe.py did, the shared probe file's student and teacher prompts (and its
        teacher_prompt_ids_thinking when train.teacher_thinking), each compared with the stored ids, exactly."""
        checks, firsts = [], {}
        for r in heldout_rows:
            firsts.setdefault(r["prompt_id"], r)
        for pid, r in firsts.items():
            if pid in by_id:
                checks.append(("held-out student", pid, r["student_prompt_ids"],
                               prompts.student_messages(by_id[pid]["question"]), False))
        for r in self.probe_rows or ():
            ex = by_id.get(r["prompt_id"])
            if ex is None:
                continue
            teacher = prompts.teacher_messages(ex["question"], ex["solution"])
            checks += [("probe student", r["prompt_id"], r["student_prompt_ids"],
                        prompts.student_messages(ex["question"]), False),
                       ("probe teacher", r["prompt_id"], r["teacher_prompt_ids"], teacher, False)]
            if self.teacher_thinking:
                checks.append(("probe teacher (thinking)", r["prompt_id"], r["teacher_prompt_ids_thinking"], teacher,
                               True))
        missing = sorted({pid for pid in firsts if pid not in by_id}
                         | {r["prompt_id"] for r in self.probe_rows or () if r["prompt_id"] not in by_id})
        diffs = []
        for where, pid, stored, messages, thinking in checks:
            rendered = prompts.encode(messages, self.tok, thinking=thinking)
            if list(stored) != list(rendered):
                diffs.append({"where": where, "prompt_id": pid, **first_difference(stored, rendered, self.tok)})
        out = {"ok": not diffs and not missing, "n_checked": len(checks), "n_heldout_prompts": len(firsts),
               "n_probe_rows": len(self.probe_rows or ()), "n_differences": len(diffs), "differences": diffs[:5],
               "missing_from_train_pool": missing[:5]}
        if diffs:
            d = diffs[0]
            out["error"] = (f"anchor 4 (prompt rendering) failed: {len(diffs)} of {len(checks)} stored prompts render "
                            f"otherwise with this run's tokenizer; first: the {d['where']} prompt of {d['prompt_id']} "
                            f"differs at position {d['position']} (stored ...{d['stored']!r}..., rendered now "
                            f"...{d['rendered']!r}...)")
        elif missing:
            out["error"] = (f"anchor 4 (prompt rendering): {len(missing)} prompts are not in the train pool built from "
                            f"the pinned datasets: {missing[:5]}")
        return out

    def anchor_grader(self, heldout_rows: Sequence[Mapping], by_id: Mapping[str, Mapping]) -> dict:
        """Anchor 5, the grader grades as on the A100: every completion of the held-out targets regraded (its text
        against its prompt's answer, train_opsd.grade_rollouts in this run's GradingPool) and compared with the stored
        reward wherever both the stored and the new grade_status are "ok"."""
        by_prompt: dict[str, list] = {}
        for r in sorted(heldout_rows, key=lambda r: (r["prompt_id"], r["sample_idx"])):
            by_prompt.setdefault(r["prompt_id"], []).append(r)
        missing = sorted(pid for pid in by_prompt if pid not in by_id)
        graded = {pid: rows for pid, rows in by_prompt.items() if pid in by_id}
        rewards, statuses = train_opsd.grade_rollouts(self.grader, [[{"text": r["text"]} for r in rows]
                                                                    for rows in graded.values()],
                                                      [by_id[pid] for pid in graded])
        compared, skipped, diffs = 0, 0, []
        for (pid, rows), new_rewards, new_statuses in zip(graded.items(), rewards, statuses):
            for r, reward, status in zip(rows, new_rewards, new_statuses):
                if r["grade_status"] != "ok" or status != "ok":
                    skipped += 1
                    continue
                compared += 1
                if int(r["reward"]) != int(reward):
                    diffs.append({"prompt_id": pid, "sample_idx": r["sample_idx"], "stored": int(r["reward"]),
                                  "new": int(reward)})
        out = {"ok": not diffs and not missing and compared > 0, "compared": compared, "skipped": skipped,
               "n_differences": len(diffs), "differences": diffs[:5], "missing_from_train_pool": missing[:5]}
        if diffs:
            shown = [(d["prompt_id"], d["sample_idx"], d["stored"], d["new"]) for d in diffs[:5]]
            out["error"] = (f"anchor 5 (the grader) failed: {len(diffs)} of {compared} held-out completions grade "
                            f"otherwise here: {shown} (prompt id, sample, stored reward, new)")
        elif missing:
            out["error"] = (f"anchor 5 (the grader): {len(missing)} held-out prompts are not in the train pool built "
                            f"from the pinned datasets: {missing[:5]}")
        elif not compared:
            out["error"] = f"anchor 5 (the grader): no completion graded ok both then and now ({skipped} skipped)"
        return out

    def check_anchors(self) -> dict:
        """The platform anchors (module docstring), on a fresh start and in the pilot, before any generation or update.
        All of them run; then any failure raises TrunkError (exit 2) with the measured and expected values. The
        results go into run_meta (phaseB.anchors) either way. Every branch reads the critic pipeline's held-out
        targets (anchors 4, 5); b2-b4 also check that they are pi_K's (H2 reads them), so a b3 whose targets are not
        stops here, before its warm-up generates."""
        import pyarrow.parquet as pq

        started = time.perf_counter()
        ac = self.pb["anchors"]
        out = {"probe_D": self.anchor_probe_D(ac["probe_rel_tol"]), "vllm_adapter": self.anchor_vllm_adapter(),
               "prompt_rendering": None, "grader": None, "sideways_critic": None}
        failed = [a["error"] for a in (out["probe_D"], out["vllm_adapter"]) if not a["ok"]]
        try:
            path = locate_heldout(self.inputs, self.pull_hub)
        except TrunkError as exc:
            failed.append(str(exc))
        else:
            rows = pq.read_table(path, columns=["prompt_id", "sample_idx", "student_prompt_ids", "text", "reward",
                                                "grade_status"]).to_pylist()
            train_pool, _ = data.load_train_pool(self.cfg)  # by id, as train_critic.generate_heldout looks them up
            by_id = {ex["id"]: ex for ex in train_pool}
            for key, anchor in (("prompt_rendering", self.anchor_rendering), ("grader", self.anchor_grader)):
                a = out[key] = anchor(rows, by_id)
                failed += [] if a["ok"] else [a["error"]]
        if self.vm is not None:
            try:
                self.heldout()  # the held-out targets must be pi_K's
            except TrunkError as exc:
                failed.append(str(exc))
            else:
                if self.inputs.critic_source == "sideways":
                    a3 = out["sideways_critic"] = self.anchor_sideways_critic(ac["v0_abs_tol"])
                    failed += [] if a3["ok"] else [a3["error"]]
        out.update(ok=not failed, seconds=round(time.perf_counter() - started, 2), checked_at=runmeta.now_iso())
        self.anchors = out
        self.record_meta(anchors=out)
        if failed:
            raise TrunkError("refusing to start: the start-up checks failed before any generation:\n  - "
                             + "\n  - ".join(failed))
        critic = out["sideways_critic"]
        logger.info("anchors passed: probe_D %.6g vs the trunk's %.6g (relative gap %.2e); the vLLM adapter holds the "
                    "fork's %d tensors; %d stored prompts render identically; %d held-out completions grade the same "
                    "(%d skipped)%s", out["probe_D"]["measured"], out["probe_D"]["recorded"],
                    out["probe_D"]["rel_diff"], out["vllm_adapter"]["n_tensors"], out["prompt_rendering"]["n_checked"],
                    out["grader"]["compared"], out["grader"]["skipped"],
                    f"; the sideways critic's V(s_0) is within {critic['max_abs_diff']:.2e} of the A100's on "
                    f"{critic['n_prompts']} prompts" if critic else "")
        return out

    def measure_heldout_K(self) -> dict:
        """H2: the branch's critic before the first policy update (b3: after its warm-up) on the critic pipeline's
        held-out targets (pi_K's samples, checked): V(s_0) per prompt against p_hat_K, the mean reward of its samples.
        EV (stats.explained_variance), its percentile bootstrap CI over prompts (phaseB.critic_heldout), bias
        (mean V(s_0) - mean p_hat_K) and the binomial noise ceiling. Writes critic_heldout_K.parquet (per prompt) and
        .json, and the summary into run_meta (phaseB.critic_heldout_K); the first metrics row carries it too."""
        h = self.heldout()
        ch = self.pb["critic_heldout"]
        started = time.perf_counter()
        v0 = train_critic.predict_states(self.vm, h["prompt_ids"], self.budget)
        p = np.asarray(h["p_hat_k"], dtype=np.float64)
        ev = stats.explained_variance(p, v0)
        ceiling = stats.binomial_noise_ceiling(p, h["n_samples"])
        summary = {
            "ev": ev, "ev_ci": stats.bootstrap_ci(stats.explained_variance_rows, (p, v0), ch["bootstrap_replicates"],
                                                  ch["bootstrap_seed"]),
            "bias": float(v0.mean() - p.mean()), "noise_ceiling": ceiling,
            "ev_over_ceiling": ev / ceiling if ev is not None and ceiling else None,
            "v0_mean": float(v0.mean()), "p_hat_k_mean": float(p.mean()), "n_prompts": int(p.size),
            "n_samples": h["n_samples"], "critic": self.inputs.critic_source, "after_warmup": self.branch == WARMUP,
            "rollout_step": self.K,
            "targets": {"file": train_opsd._rel(h["path"]), "sha256": h["sha256"], "adapter_id": h["adapter_id"]},
            "seconds": round(time.perf_counter() - started, 2), "measured_at": runmeta.now_iso()}
        rows = [{"prompt_id": pid, "source": src, "level": lv, "p_hat_k": float(pk), "v0": float(v)}
                for pid, src, lv, pk, v in zip(h["ids"], h["sources"], h["levels"], p, v0)]
        _write_parquet(rows, heldout_k_schema(), self.run_dir / f"{HELDOUT_K}.parquet")
        runmeta.atomic_write_json(self.run_dir / f"{HELDOUT_K}.json", summary)
        self.heldout_K = summary
        self.record_meta(critic_heldout_K=summary)
        ci = summary["ev_ci"]
        logger.info("H2: the %s critic%s at K=%d on %d held-out prompts x %d samples: EV %s (95%% CI %s..%s), bias %s, "
                    "noise ceiling %s", summary["critic"], " (after its warm-up)" if summary["after_warmup"] else "",
                    self.K, summary["n_prompts"], summary["n_samples"], ev, ci["low"], ci["high"], summary["bias"],
                    ceiling)
        return summary

    # -- passes

    def kl_step(self, s: int) -> bool:
        """Whether rollout step s logs KL(pi_theta || pi_K): at K (the fork check) and on probe steps (probe_every)."""
        return s == self.K or s % self.tc["probe_every"] == 0

    def probe_now(self, items: Sequence[Mapping], s: int, timings: Counter) -> dict:
        if s % self.tc["probe_every"] != 0:
            return self.no_probe()
        with _timer(timings, "probe", sync=self.cuda):
            return self.probes(items, s)

    def reference_pass(self, items: Sequence[Mapping], groups: Sequence[Sequence[int]], *, old_logprobs: bool,
                       kl: bool) -> dict:
        """No grad, before the step's update, in the micro-batches of ``groups`` (the first epoch's minibatches, formed
        as policy_backward forms them, so the first minibatch's rho is exactly 1): with ``old_logprobs``,
        ``old_logprob`` = log pi_theta(y_t) of the sampled tokens (ppo.token_logprobs, as blended_backward computes
        it), also stored as logp_s (the sampler gap); with ``kl``, the pi_K forward and per item ``kl_ref`` =
        KL(pi_theta || pi_K) per position. Returns the token-mean KL (None without ``kl``) and the token-mean entropy of
        pi_theta (ppo.token_entropy: fp32, chunked, from the same logits)."""
        total, total_H, count = 0.0, 0.0, 0
        chunk = self.tc["chunk_size"]
        for g in groups:
            mb = [items[i] for i in g]
            for idx in train_opsd.micro_batches(mb, self.tc["micro_batch_tokens"]):
                sub = [mb[i] for i in idx]
                completions = [it["completion_token_ids"] for it in sub]
                s_prompts = [it["student_prompt_ids"] for it in sub]
                cur, mask = train_opsd.policy_logits(self.model, s_prompts, completions, adapter=True, grad=False)
                lp = None
                if old_logprobs:
                    targets = scoring.completion_targets(completions, device=mask.device)
                    with torch.no_grad():
                        lp = ppo.token_logprobs(cur, targets, chunk).float().cpu().numpy()
                total_H += float(ppo.token_entropy(cur, mask, chunk).sum())
                Dn = None
                if kl:
                    with with_adapter(self.model, REF):
                        ref, _ = train_opsd.policy_logits(self.model, s_prompts, completions, adapter=True, grad=False)
                    D, _ = scoring.per_token_fkl(ref, cur, mask, chunk_size=chunk)  # KL(cur || ref)
                    Dn = D.cpu().numpy()
                    total += float(D.sum())
                    del ref, D
                for j, it in enumerate(sub):
                    n = len(it["completion_token_ids"])
                    if Dn is not None:
                        it["kl_ref"] = Dn[j, :n].copy()
                    if lp is not None:
                        it["old_logprob"] = lp[j, :n].astype(np.float32)
                        it["logp_s"] = it["old_logprob"]
                count += int(mask.sum())
                del cur, mask
        self.model.eval()
        return {"kl_to_pi_K": total / count if kl and count else None,
                "entropy": total_H / count if count else None}

    def check_fork(self, kl: float | None) -> None:
        """At the fork, before any update, the policy adapter must be the fork's: KL to the frozen copy is 0."""
        if kl is None or not (math.isfinite(kl) and abs(kl) <= KL_REF_ATOL):
            raise RuntimeError(f"at the fork, KL(pi_theta || pi_K) = {kl} (> {KL_REF_ATOL}): the policy adapter does "
                               "not reproduce the trunk's fork state")
        logger.info("fork check: KL(pi_theta || pi_K) = %.3g at K=%d", kl, self.K)

    def value_pass(self, items: Sequence[Mapping]) -> None:
        """V(s_t) per item, no grad, before the step's critic updates."""
        for it, v in zip(items, train_critic.predict(self.vm, items, self.budget)):
            it["value"] = np.asarray(v, dtype=np.float32)

    def advantages(self, items: Sequence[Mapping]) -> dict:
        """ppo.gae twice over each rollout (R at its last valid token only, V = 0 after it, EOS-ended or truncated):
        lambda_actor -> the advantages, whitened over the batch's valid tokens (once per batch); lambda_critic -> the
        value targets, which with lambda 1 and gamma 1 are R at every valid token: checked, because the critic's update
        (train_critic.minibatch_backward) trains on R. The actor's advantages are never the critic's targets. A
        non-finite V or advantage at a valid token raises NonFiniteValues first (ppo_step stops the run on it)."""
        lengths = [len(it["completion_token_ids"]) for it in items]
        T = max(lengths, default=0)
        V = torch.zeros((len(items), T), dtype=torch.float64)
        mask = torch.zeros((len(items), T), dtype=torch.bool)
        for b, (it, n) in enumerate(zip(items, lengths)):
            V[b, :n] = torch.as_tensor(it["value"], dtype=torch.float64)
            mask[b, :n] = True
        R = torch.tensor([float(it["reward"]) for it in items], dtype=torch.float64)
        A, _ = ppo.gae(V, R, mask, lam=self.pp["lambda_actor"], gamma=self.pp["gamma"])
        _, returns = ppo.gae(V, R, mask, lam=self.pp["lambda_critic"], gamma=self.pp["gamma"])
        bad_v, bad_a = int((~torch.isfinite(V[mask])).sum()), int((~torch.isfinite(A[mask])).sum())
        if bad_v or bad_a:
            raise NonFiniteValues(f"the critic's V(s_t) is not finite at {bad_v} and the advantages at {bad_a} of the "
                                  f"batch's {int(mask.sum())} valid tokens",
                                  {"n_nonfinite_values": bad_v, "n_nonfinite_advantages": bad_a,
                                   "n_tokens": int(mask.sum())})
        if not torch.equal(returns[mask], R.unsqueeze(1).expand_as(returns)[mask]):
            raise RuntimeError("the lambda_critic returns are not the reward R at every valid token, which is what the "
                               "critic trains on: phaseB.ppo.lambda_critic and gamma must be 1.0")
        white = ppo.whiten(A, mask, eps=self.pp["whiten_eps"])
        for b, (it, n) in enumerate(zip(items, lengths)):
            it["advantage"] = white[b, :n].numpy().astype(np.float32)
        raw = A[mask]
        return {"adv_mean_raw": float(raw.mean()) if raw.numel() else None,
                "adv_std_raw": float(raw.std(correction=0)) if raw.numel() else None,
                "value_mean": float(V[mask].mean()) if raw.numel() else None}

    @staticmethod
    def _padded(sub: Sequence[Mapping], key: str, shape: tuple, device) -> torch.Tensor:
        out = torch.zeros(shape, dtype=torch.float32)
        for j, it in enumerate(sub):
            values = np.asarray(it[key], dtype=np.float32)
            out[j, : values.size] = torch.from_numpy(values)
        return out.to(device)

    def policy_backward(self, mb: Sequence[Mapping], *, alpha: float, C: float | None, timings: Counter,
                        record: bool = False) -> tuple[int, ppo.PPOStats | None, float]:
        """One minibatch of the blended policy gradient, un-normalized (ppo.blended_backward per micro-batch; the
        teacher's logits only while alpha < 1). With ``record``, D goes into the items. Returns (valid tokens, the PPO
        term's stats, sum D)."""
        tc = self.tc
        n_tokens, stats_ppo, sum_D = 0, (ppo.PPOStats() if alpha > 0 else None), 0.0
        for idx in train_opsd.micro_batches(mb, tc["micro_batch_tokens"]):
            sub = [mb[i] for i in idx]
            completions = [it["completion_token_ids"] for it in sub]
            teacher = None
            if alpha < 1:
                with _timer(timings, "teacher", sync=self.cuda):
                    teacher, _ = train_opsd.policy_logits(self.model, [it["teacher_prompt_ids"] for it in sub],
                                                          completions, adapter=False, grad=False)
            with _timer(timings, "policy_update", sync=self.cuda):
                student, mask = train_opsd.policy_logits(self.model, [it["student_prompt_ids"] for it in sub],
                                                         completions, adapter=True, grad=True)
                targets = scoring.completion_targets(completions, device=mask.device)
                old = adv = None
                if alpha > 0:
                    old = self._padded(sub, "old_logprob", tuple(mask.shape), mask.device)
                    adv = self._padded(sub, "advantage", tuple(mask.shape), mask.device)
                st = ppo.blended_backward(student, mask, targets, alpha=alpha, C=C if alpha < 1 else None,
                                          clip_eps=self.pp["clip_eps"], teacher_logits=teacher, logp_old=old,
                                          advantages=adv, chunk_size=tc["chunk_size"])
                del student, teacher
            n_tokens += st.n_tokens
            if st.ppo is not None:
                stats_ppo = stats_ppo + st.ppo
            if st.sum_D is not None:
                sum_D += st.sum_D
                if record:
                    Dn = st.D.cpu().numpy()
                    for j, it in enumerate(sub):
                        it["D"] = Dn[j, : len(it["completion_token_ids"])].copy()
        self.model.eval()
        return n_tokens, stats_ppo, sum_D

    def term_norm(self, mb: Sequence[Mapping], alpha: float, C: float | None) -> float:
        """The norm of one term's minibatch gradient (alpha 1: L_PPO; alpha 0 with C 1: L_OPSD), token means as in
        the update; measured without an update (the gradient is zeroed before and after)."""
        self.optimizer.zero_grad(set_to_none=True)
        n_tokens, _, _ = self.policy_backward(mb, alpha=alpha, C=C, timings=Counter())
        losses.normalize_grads(self.params, n_tokens, "policy gradient")
        norm = grad_norm(self.params)
        self.optimizer.zero_grad(set_to_none=True)
        return norm

    def measure_ramp_constant(self, items: Sequence[Mapping], groups: Sequence[Sequence[int]]) -> dict:
        """C_b on the first Phase B batch, before any policy update (b3: after its warm-up): per minibatch of the first
        epoch, ||grad L_PPO|| and ||grad L_OPSD||, each alone; C_b = ppo.ramp_constant (ratio of medians)."""
        ppo_norms, opsd_norms = [], []
        for g in groups:
            mb = [items[i] for i in g]
            ppo_norms.append(self.term_norm(mb, 1.0, None))
            opsd_norms.append(self.term_norm(mb, 0.0, 1.0))
        C = ppo.ramp_constant(ppo_norms, opsd_norms)
        logger.info("ramp constant C_b = median %s / median %s = %.4g", [round(x, 5) for x in ppo_norms],
                    [round(x, 5) for x in opsd_norms], C)
        return {"C_b": C, "ppo_grad_norms": ppo_norms, "opsd_grad_norms": opsd_norms, "rollout_step": self.K}

    # -- the B3 warm-up

    def warmup(self) -> None:
        """B3: warmup_rollout_steps critic-only steps on fresh pi_K rollouts (those rollout steps' prompts and seeds),
        graded, each trained with the critic's offline scheme (train_critic.train_on_items: prompt-grouped
        minibatches, 1 epoch, target R) with this branch's critic optimizer, whose warmup counts these updates. The
        policy never changes. Rollouts in warmup/step_XXXX.parquet, rows in warmup/metrics.jsonl."""
        lo, hi = self.pb["warmup_rollout_steps"]
        out = self.run_dir / WARMUP_DIR
        temperature = self.cfg["sampling"]["temperature"]
        for s in range(lo, hi + 1):
            timings: Counter = Counter()
            started = time.perf_counter()
            items, sampled = self.sample_batch(s, timings)
            with _timer(timings, "critic_update", sync=self.cuda):
                m = train_critic.train_on_items(self.vm, self.critic_optimizer, self.critic_scheduler, items,
                                                grad_clip=self.cc["grad_clip"], minibatches=self.pp["minibatches"],
                                                seed=warmup_seed(self.seed, s), budget=self.budget)
            _write_parquet(rollout_rows(items, arm=self.arm, seed=self.seed, s=s, branch=self.branch, alpha=None,
                                        adapter_id=sampled["adapter_id"], temperature=temperature),
                           rollout_schema(), out / f"{step_name(s)}.parquet")
            self.warmup_rollouts += len(items)
            self.rollouts_total += len(items)
            row = {"warmup_step": s - lo + 1, "rollout_step": s, "branch": self.branch, "seed": self.seed, **m,
                   "reward_mean": float(np.mean([it["reward"] for it in items])), "adapter_id": sampled["adapter_id"],
                   "rollout_sha": rollout.rollout_sha(items),
                   "prompt_ids_sha": rollout.prompt_ids_sha(self.schedule.step_ids(s)),
                   "rollouts_total": self.rollouts_total, "grading": sampled["grading"],
                   "new_tokens": sampled["generation"]["new_tokens"],
                   "timings": {k: round(v, 3) for k, v in timings.items()},
                   "wall_seconds": round(time.perf_counter() - started, 2), "finished_at": runmeta.now_iso()}
            data.append_jsonl(out / train_opsd.METRICS, [row])
            self.totals["warmup_rollouts"] += len(items)
            self.totals["new_tokens"] += sampled["generation"]["new_tokens"]
            logger.info("B3 warm-up %d/%d (rollout step %d): online MSE %s EV %s, reward %.3f", s - lo + 1,
                        hi - lo + 1, s, m[train_critic.ONLINE + "token_mse"], m[train_critic.ONLINE + "token_ev"],
                        row["reward_mean"])
        self.warmup_done = True
        self.save_state(self.run_dir / train_opsd.RESUME_DIR, self.K)  # a resume does not redo the warm-up
        self.record_meta(warmup={"rollout_steps": [lo, hi], "rollouts": self.warmup_rollouts,
                                 "finished_at": runmeta.now_iso()})

    # -- the steps

    def begin(self) -> tuple[Counter, float]:
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        return Counter(dict.fromkeys(TIMING_KEYS, 0.0)), time.perf_counter()

    def b1_step(self, s: int) -> dict:
        """B1: Phase A's vanilla OPSD step (Trainer.opsd_pass and opsd_update: the sampler-gap stop, deferred
        normalization, clip, the non-finite guards, AdamW), plus, at K and on probe steps (kl_step), the KL to pi_K and
        the entropy before the update (null on the other steps)."""
        timings, started = self.begin()
        items, sampled = self.sample_batch(s, timings)
        probe = self.probe_now(items, s, timings)
        ref = {"kl_to_pi_K": None, "entropy": None}
        if self.kl_step(s):
            with _timer(timings, "old_logprobs", sync=self.cuda):
                ref = self.reference_pass(items, [list(range(len(items)))], old_logprobs=False, kl=True)
        if s == self.K:
            self.check_fork(ref["kl_to_pi_K"])
        opsd = self.opsd_pass(s, items, timings)
        _, norm, lr = self.opsd_update(s, items, probe, opsd, timings)
        for it in items:
            it["old_logprob"] = it["logp_s"]  # pi_theta's log-probs before the update, from the OPSD pass
            it["answer"] = scoring.answer_token_mask(it["completion_token_ids"], self.tok)
        summary = train_opsd.summarize_step(items, self.arm)
        if self.teacher_thinking:
            summary.update(train_opsd.thinking_stats(items))
        row = {"step": s + 1, "rollout_step": s, "branch": self.branch, "seed": self.seed, "ramp": self.variant,
               "alpha": None, "lr": lr, **summary, "grad_norm_preclip": norm, "clipped": norm > self.tc["grad_clip"],
               "kl_to_pi_K": ref["kl_to_pi_K"], "entropy": ref["entropy"], **probe,
               "n_micro_batches": opsd["n_micro_batches"], "micro_batch_tokens": self.tc["micro_batch_tokens"]}
        data.append_jsonl(self.run_dir / train_opsd.TOP_TOKENS, [{
            "step": s + 1, "rollout_step": s,
            "tokens": train_opsd.top_tokens(items, self.tok, self.tc["top_tokens"], self.tc["top_tokens_context"])}])
        return self.finish(s, items, sampled, row, timings, started, alpha=None)

    def ppo_step(self, s: int) -> dict:
        """B2-B4: one PPO step (module docstring)."""
        tc, pp, cc = self.tc, self.pp, self.cc
        step = s + 1
        alpha = ppo.ramp_alpha(step, self.K, self.ramp_steps)
        timings, started = self.begin()
        items, sampled = self.sample_batch(s, timings)
        probe = self.probe_now(items, s, timings)
        groups0 = train_critic.prompt_minibatches(items, pp["minibatches"], minibatch_seed(self.seed, s, 0))
        with _timer(timings, "old_logprobs", sync=self.cuda):  # the pi_K forward at K and on probe steps only
            ref = self.reference_pass(items, groups0, old_logprobs=True, kl=self.kl_step(s))
        if s == self.K:
            self.check_fork(ref["kl_to_pi_K"])
        # a stop's metrics row: the step's ramp weight and what it sampled with
        at_stop = {"alpha": alpha, "kl_to_pi_K": ref["kl_to_pi_K"], "adapter_id": sampled["adapter_id"]}
        gap = train_opsd.sampler_gap(items)
        if self.gap_stop is not None and gap is not None and not gap <= self.gap_stop:  # before any update
            self.stop(s, items, probe, {"reason": "sampler_gap", "step": step, "value": gap,
                                        "threshold": self.gap_stop},
                      f"the sampler gap is {gap:.4g} nats, above train.sampler_gap_stop={self.gap_stop}", **at_stop)
        with _timer(timings, "values", sync=self.cuda):
            self.value_pass(items)
        # the critic before the step's updates: V(s_0) against R (EV), and its bias mean V(s_0) - mean R
        v0 = [float(it["value"][0]) for it in items if len(it["value"])]
        r0 = [float(it["reward"]) for it in items if len(it["value"])]
        pre = {"ev_v0": train_critic.ev_v0(items, [it["value"] for it in items]),
               "ev_v0_reward": stats.explained_variance(r0, v0), "v0_mean": float(np.mean(v0)) if v0 else None,
               "critic_bias": float(np.mean(v0) - np.mean(r0)) if v0 else None}
        try:
            adv = self.advantages(items)
        except NonFiniteValues as exc:  # before any update: the state after s updates is saved
            self.stop(s, items, probe, {"reason": "non_finite_values", "step": step, **exc.info}, str(exc), **at_stop)
        measured = None
        if self.C is None and self.ramp_steps > 1:  # the first batch of a ramp: C_b, before any policy update
            with _timer(timings, "ramp_constant", sync=self.cuda):
                measured = self.measure_ramp_constant(items, groups0)
            self.C, self.C_info = measured["C_b"], measured
            self.record_meta(ramp_constant=measured)

        snap = self.snapshot()
        lrs, lrs_critic, norms, critic_norms, clipped = [], [], [], [], 0
        ppo_by_epoch, sum_D0, n0, rho, term_norms = [], 0.0, 0, None, None
        sse_total, n_value, sse_by_epoch = 0.0, 0, []
        online_values: list = [None] * len(items)
        online_ev: list = []
        for epoch in range(pp["epochs"]):
            groups = groups0 if epoch == 0 else train_critic.prompt_minibatches(
                items, pp["minibatches"], minibatch_seed(self.seed, s, epoch))
            epoch_stats, epoch_sse, epoch_n = ppo.PPOStats(), 0.0, 0
            for m, g in enumerate(groups):
                mb = [items[i] for i in g]
                first = epoch == 0 and m == 0
                if first and alpha < 1:  # the two terms' gradient norms on the first minibatch of a ramp step
                    with _timer(timings, "ramp_constant", sync=self.cuda):
                        term_norms = ((measured["ppo_grad_norms"][0], measured["opsd_grad_norms"][0]) if measured
                                      else (self.term_norm(mb, 1.0, None), self.term_norm(mb, 0.0, 1.0)))
                self.optimizer.zero_grad(set_to_none=True)
                n_tok, st, sum_D = self.policy_backward(mb, alpha=alpha, C=self.C, timings=timings,
                                                        record=epoch == 0)
                if first:
                    try:
                        rho = ppo.check_rho(st, pp["rho_tol"])
                    except ppo.RhoCheckError as exc:
                        self.stop(s, items, probe, {"reason": "rho_check", "step": step,
                                                    "rho_dev_mean": st.rho_dev_mean, "rho_dev_max": st.rho_dev_max,
                                                    "tol": pp["rho_tol"]}, str(exc), **at_stop)
                loss_opsd = sum_D / n_tok if n_tok and alpha < 1 else 0.0
                loss = alpha * (st.loss if st.loss is not None else 0.0) + (1 - alpha) * (self.C or 0.0) * loss_opsd
                with _timer(timings, "policy_update", sync=self.cuda):
                    losses.normalize_grads(self.params, n_tok, "policy gradient")
                    norm = float(torch.nn.utils.clip_grad_norm_(self.params, tc["grad_clip"]))
                if not (math.isfinite(loss) and math.isfinite(norm)):
                    self.stop(s, items, probe, {"reason": "non_finite", "step": step, "epoch": epoch, "minibatch": m,
                                                "loss": loss, "grad_norm_preclip": norm},
                              f"the policy loss is {loss} and its pre-clip gradient norm {norm} (epoch {epoch}, "
                              f"minibatch {m})", snap=snap, **at_stop)
                lrs.append(float(self.optimizer.param_groups[0]["lr"]))
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                norms.append(norm)
                clipped += norm > tc["grad_clip"]
                epoch_stats = epoch_stats + st
                if epoch == 0:
                    sum_D0, n0 = sum_D0 + sum_D, n0 + n_tok
                # the critic, on the same minibatch: its forward and backward under adapter "v"
                with _timer(timings, "critic_update", sync=self.cuda):
                    with self.vm.activated():
                        values, sse, n_valid, _ = train_critic.minibatch_backward(self.vm, self.critic_optimizer, mb,
                                                                                  self.budget)
                    c_norm = 0.0
                    if n_valid:
                        losses.normalize_grads(self.vm.parameters(), n_valid, "critic gradient")
                        c_norm = float(torch.nn.utils.clip_grad_norm_(self.vm.parameters(), cc["grad_clip"]))
                if not (math.isfinite(sse) and math.isfinite(c_norm)):
                    self.stop(s, items, probe, {"reason": "non_finite", "step": step, "epoch": epoch, "minibatch": m,
                                                "value_loss": sse / max(n_valid, 1), "critic_grad_norm": c_norm},
                              f"the value loss sum is {sse} and the critic's pre-clip gradient norm {c_norm} (epoch "
                              f"{epoch}, minibatch {m})", snap=snap, **at_stop)
                if n_valid:
                    lrs_critic.append(float(self.critic_optimizer.param_groups[0]["lr"]))
                    self.critic_optimizer.step()
                    self.critic_scheduler.step()
                    critic_norms.append(c_norm)
                self.critic_optimizer.zero_grad(set_to_none=True)
                epoch_sse, epoch_n = epoch_sse + sse, epoch_n + n_valid
                if epoch == 0:  # each minibatch's V from its own forward, before its update: online validation
                    for i, v in zip(g, values):
                        online_values[i] = v
                    kept = [(i, v) for i, v in zip(g, values) if v is not None and len(v)]
                    R = np.concatenate([np.full(len(v), float(items[i]["reward"])) for i, v in kept]) if kept else []
                    online_ev.append(stats.explained_variance(R, np.concatenate([v for _, v in kept]))
                                     if kept else None)
            ppo_by_epoch.append(epoch_stats)
            sse_by_epoch.append(epoch_sse / epoch_n if epoch_n else None)
            sse_total, n_value = sse_total + epoch_sse, n_value + epoch_n
        if self.cuda:
            torch.cuda.empty_cache()

        total = ppo.PPOStats()
        for es in ppo_by_epoch:
            total = total + es
        row = {"step": step, "rollout_step": s, "branch": self.branch, "seed": self.seed, "ramp": self.variant,
               "alpha": alpha, "C_b": self.C, **({"ramp_constant": measured} if measured else {}),
               "lr": lrs[0] if lrs else None, "lrs": lrs, "lr_critic": lrs_critic[0] if lrs_critic else None,
               **batch_stats(items), **probe, "kl_to_pi_K": ref["kl_to_pi_K"], "entropy": ref["entropy"],
               "loss_ppo": ppo_by_epoch[0].loss, "loss_ppo_by_epoch": [es.loss for es in ppo_by_epoch],
               "loss_opsd": sum_D0 / n0 if alpha < 1 and n0 else None,
               "token_mean_D": sum_D0 / n0 if alpha < 1 and n0 else None,
               "clip_frac": total.clip_frac, "clip_frac_by_epoch": [es.clip_frac for es in ppo_by_epoch],
               "approx_kl": total.approx_kl, "approx_kl_by_epoch": [es.approx_kl for es in ppo_by_epoch],
               "rho_dev_mean": rho["rho_dev_mean"] if rho else None,
               "rho_dev_max": rho["rho_dev_max"] if rho else None,
               "grad_norm_preclip": max(norms) if norms else None, "grad_norms_preclip": norms, "clipped": clipped,
               "grad_norm_ppo_mb0": term_norms[0] if term_norms else None,
               "grad_norm_opsd_mb0": term_norms[1] if term_norms else None,
               "value_loss": sse_total / n_value if n_value else None, "value_loss_by_epoch": sse_by_epoch,
               "critic_grad_norms": critic_norms, "online_ev_by_minibatch": online_ev,
               **train_critic.online_metrics(items, online_values), **pre, **adv,
               "n_updates": len(norms), "n_critic_updates": len(critic_norms),
               # token budgets: the policy's (fixed, as Phase A's); the critic's, halved and retried on an OOM
               "micro_batch_tokens": tc["micro_batch_tokens"], "critic_micro_batch_tokens": self.budget.tokens,
               "critic_oom_halvings": self.budget.halvings}
        if s == self.K and self.heldout_K is not None:
            row["critic_heldout_K"] = self.heldout_K  # H2, measured before this first update
        return self.finish(s, items, sampled, row, timings, started, alpha=alpha)

    def finish(self, s: int, items: Sequence[Mapping], sampled: Mapping, row: dict, timings: Counter,
               started: float, alpha: float | None) -> dict:
        """Rollouts parquet, checkpoints (policy adapter in vLLM's format, its sha256 in the row; the critic), evals,
        the metrics row, resume states and Hub pushes of policy step s+1."""
        step, run_dir = s + 1, self.run_dir
        memory = train_opsd.gpu_memory() if self.cuda else {"peak_gpu_mem_gb": None, "gpu_mem_used_gb": None}
        _write_parquet(rollout_rows(items, arm=self.arm, seed=self.seed, s=s, branch=self.branch, alpha=alpha,
                                    adapter_id=sampled["adapter_id"], temperature=self.cfg["sampling"]["temperature"]),
                       rollout_schema(), run_dir / train_opsd.ROLLOUTS_DIR / f"{step_name(s)}.parquet")
        saved = None  # adapters/step_XXXX's sha256: scripts/eval_final.py checks the adapter it evaluates against it
        if step % self.tc["checkpoint_every"] == 0 or step in self.eval_at or step == self.last:
            with _timer(timings, "save"):
                path = checkpoint.save_adapter(self.model, run_dir / train_opsd.ADAPTERS_DIR / step_name(step),
                                               selected_adapters=[POLICY])
                saved = rollout.adapter_sha256(path)
                if self.vm is not None:
                    checkpoint.write_dir_atomic(run_dir / CRITICS_DIR / step_name(step), self.vm.save)
        if step in self.eval_at:
            with _timer(timings, "eval"):
                self.evaluate(step)
        if step == self.last and not self.pilot:  # Fig 3: the K+N_B policy, which samples no batch
            with _timer(timings, "final_kl", sync=self.cuda):
                final = self.reference_pass(items, [list(range(len(items)))], old_logprobs=False, kl=True)
                row.update(final_kl_to_pi_K=final["kl_to_pi_K"], final_kl_to_base=self.mean_kl(items, "kl_to_base"))
        self.rollouts_total += len(items)  # before the row and the state: both count this step
        row.update(**train_opsd.truncation_counts(items, self.cfg["sampling"]["max_new_tokens"]),
                   rollouts_total=self.rollouts_total,
                   new_tokens=sampled["generation"]["new_tokens"],
                   new_tokens_per_s=sampled["generation"]["new_tokens_per_s"], grading=sampled["grading"], **memory,
                   adapter_id=sampled["adapter_id"], adapter_sha256=saved, rollout_sha=rollout.rollout_sha(items),
                   prompt_ids_sha=rollout.prompt_ids_sha(self.schedule.step_ids(s)),
                   by_group=train_opsd.group_metrics(items))
        row.update(timings={k: round(v, 3) for k, v in timings.items()},
                   wall_seconds=round(time.perf_counter() - started, 2), finished_at=runmeta.now_iso())
        data.append_jsonl(run_dir / train_opsd.METRICS, [row])  # before the state: a crash redoes the step
        self.log_step(row)
        extra: Counter = Counter()
        if step == self.K + 1 or step % self.tc["checkpoint_every"] == 0 or step == self.last:
            with _timer(extra, "save"):
                self.save_state(run_dir / train_opsd.RESUME_DIR, step)
        push, include_resume = push_plan(step, self.last, self.cfg)
        if push and self.hub.repo:
            extra["push"] += self.hub.push(f"phaseB {run_name(self.cfg)} step {step}", include_resume=include_resume)
        if extra:
            for key, value in extra.items():
                timings[key] += value
            row["timings"] = {k: round(v, 3) for k, v in timings.items()}
            row["wall_seconds"] = round(time.perf_counter() - started, 2)
            row["finished_at"] = runmeta.now_iso()  # the step's end: [finished_at - wall_seconds, finished_at]
            keep = [r for r in read_rows(run_dir / train_opsd.METRICS) if r.get("step") != step]
            train_opsd._rewrite_rows(run_dir / train_opsd.METRICS, [*keep, row])
        self.totals["rollouts"] += len(items)
        return row

    def log_step(self, row: Mapping) -> None:
        def fmt(x):
            return "n/a" if x is None else f"{x:.4g}"

        logger.info("step %d/%d [%s s%d] alpha %s reward %s gap %s KL(pi_K) %s entropy %s loss_ppo %s loss_opsd %s "
                    "grad %s value loss %s (%.1fs, peak %s GB)", row["step"], self.last, self.branch, self.seed,
                    fmt(row.get("alpha")), fmt(row.get("reward_mean")), fmt(row.get("sampler_gap")),
                    fmt(row.get("kl_to_pi_K")), fmt(row.get("entropy")), fmt(row.get("loss_ppo")),
                    fmt(row.get("loss_opsd", row.get("loss"))), fmt(row.get("grad_norm_preclip")),
                    fmt(row.get("value_loss")), row["wall_seconds"], row.get("peak_gpu_mem_gb"))
        gap = row.get("sampler_gap")
        if gap is not None and gap > self.tc["sampler_gap_warn"]:
            logger.warning("step %d: sampler_gap %.3f > %.3f nats: vLLM may be sampling with a stale adapter",
                           row["step"], gap, self.tc["sampler_gap_warn"])

    def eval_fork(self) -> None:
        """b1, once per seed: the eval of pi_K (policy step K), on the fork's adapter."""
        if any(r.get("step") == self.K for r in read_rows(self.run_dir / train_opsd.EVALS)):
            return
        checkpoint.save_adapter(self.model, self.run_dir / train_opsd.ADAPTERS_DIR / step_name(self.K),
                                selected_adapters=[POLICY])
        self.evaluate(self.K)

    def run(self, start: int) -> dict:
        if not self.warmup_done:
            self.warmup()
        if self.vm is not None and start == self.K:  # H2, before the first policy update (b3: after its warm-up)
            self.measure_heldout_K()
        if self.branch == "b1" and start == self.K and not self.pilot:
            self.eval_fork()
        for s in range(start, self.last):
            row = self.b1_step(s) if self.branch == "b1" else self.ppo_step(s)
            self.totals["steps"] += 1
            self.totals["new_tokens"] += row["new_tokens"]
            self.totals["generation_seconds"] += row["timings"]["generate"]
        return dict(self.totals)

    # -- the pilot's checks

    def round_trip(self) -> dict:
        """The pilot's checkpoint check, after its last step: resume/ (saved there) goes back through the resume path
        (resume_point's identity checks, restore) and must equal the live state: every policy and critic tensor, both
        optimizers and schedulers, the RNG streams and C_b."""
        path = self.run_dir / train_opsd.RESUME_DIR
        started = time.perf_counter()
        live = {**self.snapshot(), "C_b": self.C, "ramp_constant": self.C_info}
        try:
            meta = resume_point(self.run_dir, self.cfg, chash=self.chash, inputs=self.inputs,
                                pool_stats=self.pool_stats, git=self.git)
            identity = None if meta is not None else "no resume state"
        except ResumeError as exc:  # e.g. a pilot run with --allow_dirty: its state cannot be resumed
            meta, identity = checkpoint.read_state_meta(path), str(exc)
        loaded_step = meta.get("step") if meta else None
        differences = []
        if meta is not None:
            try:
                self.restore(path)  # checks every part before it loads any
            except ResumeError as exc:
                differences = [f"restore refused: {exc}"]
            else:
                loaded = {**self.snapshot(), "C_b": self.C, "ramp_constant": self.C_info}
                differences = _differences(live, loaded)
        ok = identity is None and not differences and loaded_step == self.last
        parts = [*POLICY_PARTS, *(CRITIC_PARTS if self.vm is not None else ())]
        out = {"ok": ok, "step": loaded_step, "identity": identity or "accepted", "differences": differences[:20],
               "n_differences": len(differences), "parts": parts,
               "size_gb": round(dir_size_gb(path), 3) if path.is_dir() else None,
               "seconds": round(time.perf_counter() - started, 2)}
        (logger.info if ok else logger.error)("checkpoint round trip at policy step %s: %s", loaded_step,
                                              "identical" if ok else out)
        return out

    def adapters_info(self, rows: Sequence[Mapping]) -> dict:
        """What the pilot loaded: the policy adapter (the fork's file, and whether vLLM's first adapter was exactly
        it), the KL to pi_K at the fork, and the critic (b2: the sideways checkpoint; b3, b4: fresh)."""
        first = next((r for r in rows if r.get("rollout_step") == self.K), None) or {}
        policy = {"adapter": POLICY, "source": train_opsd._rel(self.inputs.fork_adapter),
                  "sha256": self.inputs.fork_adapter_sha256, "n_tensors": len(self.params),
                  "kl_to_pi_K_at_fork": first.get("kl_to_pi_K"),
                  "vllm_first_adapter_is_the_fork_file": (first["adapter_id"] == self.inputs.fork_adapter_sha256
                                                          if first.get("adapter_id") else None)}
        critic = None
        if self.vm is not None:
            critic = {**(self.inputs.critic_record() or {}), "adapter": self.vm.adapter,
                      "n_tensors": len(self.vm.adapter_parameters()), "head_in_features": self.vm.head.in_features}
        return {"policy": policy, "critic": critic}

    def pilot_evals(self) -> dict:
        """The pilot's evals after its steps, on the last step's adapter: the production eval (Trainer.evaluate:
        evaluation.eval_checkpoint, both sets, mean@k, limit train.eval_limit = --pilot_eval), timed; then MATH-500
        alone, timed, from which the projection estimates a MATH-500 mean@16 eval. They exercise the eval path on the
        platform before the real runs."""
        limit = self.tc["eval_limit"]
        started = time.perf_counter()
        row = self.evaluate(self.last)
        t_eval = time.perf_counter() - started
        configs = [c for c in evaluation.load_eval_configs(self.cfg) if c["name"] == "math500"]
        if not configs:
            raise ValueError(f"{self.cfg['eval']['config']} defines no math500 eval")
        started = time.perf_counter()
        out = evaluation.eval_checkpoint(self.cfg, adapter_path=self.run_dir / train_opsd.ADAPTERS_DIR /
                                         step_name(self.last), llm=self.llm, grader=self.grader, eval_configs=configs,
                                         output_dir=self.run_dir / PILOT_EVAL_DIR / "math500", limit=limit)
        t_math = time.perf_counter() - started
        math500 = out["summary"].get("math500") or {}
        result = {"limit": limit, "samples_per_prompt": self.cfg["eval"]["samples_per_prompt"], "step": self.last,
                  "t_eval_s": round(t_eval, 3), "summary": row["evals"],
                  "math500": {"t_s": round(t_math, 3), "generation_s": math500.get("generation_seconds"),
                              "score": math500.get("score"), "n": math500.get("n")}}
        logger.info("pilot evals: the production eval (both sets) %.1f s, MATH-500 alone %.1f s (generation %s s)",
                    t_eval, t_math, result["math500"]["generation_s"])
        return result


# ----------------------------------------------------------------------------------------------- the pilot


def phase_times(cfg: Mapping, rows: Sequence[Mapping]) -> dict:
    """The pilot's per-phase mean seconds over its completed steps (``rows``; a stop's row has no timings), in the
    projection's notation:
      t_gen  = generate + grade + save + probe / probe_every (probe: its mean over the steps that probed)
      t_ref  = old_logprobs, t_val = values, t_pol = policy_update, t_crit = critic_update
      t_tea  = teacher, over the ramp steps (alpha < 1)
      t_cb   = ramp_constant at the first step (measuring C_b)
      t_tn   = ramp_constant on a later ramp step (the two terms' norms on the first minibatch)
    Each is None when the pilot did not measure it."""
    done = [r for r in rows if "early_stop" not in r and r.get("timings")]

    def mean(key: str, sel: Sequence[Mapping]) -> float | None:
        return float(np.mean([float(r["timings"].get(key) or 0.0) for r in sel])) if sel else None

    ramp = [r for r in done if r.get("alpha") is not None and r["alpha"] < 1]
    first = [r for r in ramp if r.get("ramp_constant")]
    probed = [r for r in done if r.get("probe_D") is not None]
    t_probe = mean("probe", probed)
    t_gen = None
    if done:
        t_gen = (mean("generate", done) + mean("grade", done) + mean("save", done)
                 + (t_probe or 0.0) / cfg["train"]["probe_every"])
    return {"t_gen": t_gen, "t_probe": t_probe, "t_ref": mean("old_logprobs", done), "t_val": mean("values", done),
            "t_pol": mean("policy_update", done), "t_crit": mean("critic_update", done),
            "t_tea": mean("teacher", ramp), "t_cb": mean("ramp_constant", first),
            "t_tn": mean("ramp_constant", [r for r in ramp if not r.get("ramp_constant")]),
            "n_steps": len(done), "n_ramp_steps": len(ramp)}


PROJECTION_FORMULAS = {
    "switch_step": "t_sw = t_gen + t_ref + t_val + t_pol + t_crit",
    "ramp_run": "N_B t_sw + (R - 1)(t_tea + t_tn) + t_cb",
    "b1_step": "t_gen + t_ref / probe_every + t_tea / E + t_pol / E (an estimate: b1's reference pass runs on probe "
               "steps only, and one pass where PPO makes E = ppo.epochs)",
    "b3_extra": "W (t_gen + t_crit / E), W = the warm-up's rollout steps (one epoch per batch)",
    "evals_per_run": "len(eval_steps) t_eval, plus b1's fork eval",
    "final_evals": "(2 per run + 1 per seed + 1 base) t_eval16, seeds 0 and 1",
    "seed2_run": "the run + 2 t_eval16 (its K+20 and K+N_B final evals), + t_eval16 for seed 2's pi_K on its first "
                 "run: a seed-2 run is planned only with its evals",
    "t_eval16": "(final_eval.samples_per_prompt / eval.samples_per_prompt) x the MATH-500-alone eval: generating and "
                "grading both scale with the samples",
    "stage": "hours = seconds x (1 + margin) / 3600; a stage runs only if it fits the hours left",
}


def projection(cfg: Mapping, times: Mapping, *, t_eval: float | None, t_eval16: float | None, hours: float | None,
               pilot_hours: float | None = None) -> dict:
    """Decision 5's stages, in order (STAGE_PLAN), projected from the pilot's per-phase mean seconds (phase_times),
    with N_B = phaseB.steps, R = phaseB.ramp_steps and E = phaseB.ppo.epochs:
      switch step    t_sw = t_gen + t_ref + t_val + t_pol + t_crit
      ramp run       N_B t_sw + (R - 1)(t_tea + t_tn) + t_cb
      switch run     N_B t_sw
      b1 step        t_gen + t_ref / probe_every + t_tea / E + t_pol / E   (an estimate: b1's reference pass runs on
                     probe steps only, and one pass instead of E; the PPO t_ref, a mean over the pilot's steps, the
                     first of them a probe step, slightly overestimates)
      b3 extra       W (t_gen + t_crit / E), W = the warm-up's rollout steps (one epoch per batch)
      evals per run  len(eval_steps(N_B)) t_eval, plus b1's fork eval
      final evals    (2 per run + 1 per seed + 1 base) t_eval16, seeds 0 and 1
      seed-2 run     the run + 2 t_eval16 (its final evals), + t_eval16 (seed 2's pi_K) on its first run (v1.5.1):
                     the report pools seed 2 only with its mean@16 evals, so a seed-2 run is planned only with them
    t_eval: the pilot's production eval (both sets, mean@4); t_eval16: MATH-500 at mean@16, the MATH-500-alone eval x
    (16 / 4). Each stage's hours carry phaseB.pilot.margin. With ``hours`` (the GPU hours left after the pilot), a
    stage is planned only if it fits the hours left; the final-evals stage covers seeds 0 and 1's runs of the stages
    planned before it, and a stage that does not fit lists, in order, the runs that do (runs_that_fit; a seed-2 run
    with its evals). Also the largest N_B in [phaseB.pilot.min_steps, the warm-up's first rollout step - K] for which
    the primary stage alone fits ``hours``. Without t_eval / t_eval16 (--pilot_eval none or N), evals count as 0 and
    are flagged."""
    pb, pc = cfg["phaseB"], cfg["phaseB"]["pilot"]
    R, E, K = pb["ramp_steps"], pb["ppo"]["epochs"], pb["fork_step"]
    lo, hi = pb["warmup_rollout_steps"]
    margin, n_b = pc["margin"], pb["steps"]
    out = {"available": False, "formulas": PROJECTION_FORMULAS, "margin": margin, "n_b": n_b, "ramp_steps": R,
           "hours": hours, "t_eval_s": t_eval, "t_eval16_s": t_eval16,
           "evals_included": t_eval is not None and t_eval16 is not None, "stages": [], "largest_n_b": None,
           "hours_for_min_steps": None}
    if pb["branch"] == "b1":
        out["why"] = ("a b1 pilot measures no PPO phase (values, critic updates, C_b, the term norms): run the pilot "
                      "on b2 of the ramp variant (README)")
        return out
    if R == 1:
        out["why"] = ("a switch pilot cannot estimate b1 or the ramp: it never computes the teacher's logits, C_b or "
                      "the term norms. Run the pilot on b2 of the ramp variant (configs/phaseB.yaml, README)")
        return out
    needed = ("t_gen", "t_ref", "t_val", "t_pol", "t_crit", "t_tea", "t_cb", "t_tn")
    missing = [k for k in needed if times.get(k) is None]
    if missing:
        out["why"] = f"the pilot did not measure {missing} (it needs two steps with alpha < 1)"
        return out
    t = times
    ev, ev16 = t_eval or 0.0, t_eval16 or 0.0
    t_sw = t["t_gen"] + t["t_ref"] + t["t_val"] + t["t_pol"] + t["t_crit"]
    t_b1 = t["t_gen"] + t["t_ref"] / cfg["train"]["probe_every"] + t["t_tea"] / E + t["t_pol"] / E
    ramp_extra = (R - 1) * (t["t_tea"] + t["t_tn"]) + t["t_cb"]
    b3_extra = (hi - lo + 1) * (t["t_gen"] + t["t_crit"] / E)

    def run_seconds(branch: str, kind: str, n: int) -> float:
        evals = len(eval_steps(cfg, n)) * ev
        if branch == "b1":
            return n * t_b1 + evals + ev  # + b1's fork eval
        return (n * t_sw + (ramp_extra if kind == "ramp" else 0.0) + (b3_extra if branch == WARMUP else 0.0)
                + evals)

    def h(seconds: float) -> float:
        return seconds * (1.0 + margin) / 3600.0

    out.update(available=True, t_switch_step_s=t_sw, t_b1_step_s=t_b1, ramp_extra_s=ramp_extra, b3_extra_s=b3_extra)
    planned: list[tuple] = []  # runs of the stages planned so far
    used = 0.0
    for key, label, runs in STAGE_PLAN:
        entry: dict = {"stage": key, "label": label}
        if key == "pilot":
            entry.update(hours=pilot_hours, done=True)
            out["stages"].append(entry)
            continue
        if key == "base_eval":
            seconds = ev
        elif key == "final_evals":
            done = [r for r in planned if r[2] in PRIMARY_SEEDS]
            seconds = (2 * len(done) + len({r[2] for r in done}) + 1) * ev16
            entry["targets"] = {"runs": len(done), "seeds": len({r[2] for r in done}), "base": 1}
        else:
            per_run = {}
            for i, r in enumerate(runs):
                evals16 = (2 + (i == 0)) * ev16 if r[2] == EXTRA_SEED else 0.0  # a seed-2 run with its final evals
                per_run[plan_name(cfg, *r)] = run_seconds(*r[:2], n_b) + evals16
            entry["runs"] = {name: h(sec) for name, sec in per_run.items()}
            seconds = sum(per_run.values())
        entry["hours"] = h(seconds)
        fits = hours is None or used + entry["hours"] <= hours
        entry["fits"] = None if hours is None else fits
        if fits:
            used += entry["hours"]
            planned += list(runs)
            entry["running_total"] = used
        elif runs:  # in order, how many of its runs would fit the hours left
            left, prefix = hours - used, []
            for name, run_hours in entry["runs"].items():
                if run_hours > left:
                    break
                left -= run_hours
                prefix.append(name)
            entry["runs_that_fit"] = prefix
        out["stages"].append(entry)
    out["total_hours"] = used

    def primary_hours(n: int) -> float:
        return h(sum(run_seconds(b, k, n) for b, k, _ in STAGE_PLAN[2][2]))

    cap = lo - K
    out["hours_for_min_steps"] = primary_hours(pc["min_steps"])
    if hours is not None:
        fitting = [n for n in range(pc["min_steps"], cap + 1) if primary_hours(n) <= hours]
        out["largest_n_b"] = max(fitting) if fitting else None
    return out


def pilot_report(cfg: Mapping, rows: Sequence[Mapping], hours: float | None, *, adapters: Mapping | None = None,
                 round_trip: Mapping | None = None, stopped: Mapping | None = None, anchors: Mapping | None = None,
                 heldout_k: Mapping | None = None, evals: Mapping | None = None,
                 pilot_seconds: float | None = None) -> dict:
    """What the pilot measured (``rows``: its metrics rows, a stop's row included), and what comes out of it:
    - the anchors and H2 (as a real start measures them), the adapters, the checkpoint round trip, the evals;
    - the projection (projection: decision 5's stages and the largest N_B >= phaseB.pilot.min_steps for the primary
      stage), from the per-phase mean timings of the completed steps;
    - Phase B's train.sampler_gap_stop = max(gap_stop_floor, gap_stop_factor x the mean sampler gap of its steps),
      to commit to configs/phaseB.yaml before the full runs."""
    pc = cfg["phaseB"]["pilot"]
    done = [r for r in rows if "early_stop" not in r]
    gaps = [r["sampler_gap"] for r in rows if r.get("sampler_gap") is not None]
    gap_mean = float(np.mean(gaps)) if gaps else None
    times = phase_times(cfg, rows)
    full = evals is not None and evals.get("limit") is None
    t_eval = evals["t_eval_s"] if full else None
    factor = cfg["phaseB"]["final_eval"]["samples_per_prompt"] / cfg["eval"]["samples_per_prompt"]
    t_eval16 = factor * evals["math500"]["t_s"] if full else None
    proj = projection(cfg, times, t_eval=t_eval, t_eval16=t_eval16, hours=hours,
                      pilot_hours=pilot_seconds / 3600 if pilot_seconds is not None else None)
    return {"steps": [r["step"] for r in rows], "alpha": [r.get("alpha") for r in rows],
            "ramp": [r.get("ramp") for r in rows],
            "t_step_s": float(np.mean([r["wall_seconds"] for r in done])) if done else None,
            "timings_mean_s": ({k: float(np.mean([r["timings"].get(k, 0.0) for r in done])) for k in TIMING_KEYS}
                               if done else {}),
            "phase_times_s": times,
            "sampler_gap": [r.get("sampler_gap") for r in rows], "sampler_gap_mean": gap_mean,
            "sampler_gap_stop": (max(pc["gap_stop_floor"], pc["gap_stop_factor"] * gap_mean)
                                 if gap_mean is not None else None),
            "gap_stop_floor": pc["gap_stop_floor"], "gap_stop_factor": pc["gap_stop_factor"],
            "rho_dev_mean": [r.get("rho_dev_mean") for r in rows], "rho_dev_max": [r.get("rho_dev_max") for r in rows],
            "entropy": [r.get("entropy") for r in rows],
            "C_b": next((r["C_b"] for r in rows if r.get("C_b") is not None), None),
            "peak_gpu_mem_gb": max((r.get("peak_gpu_mem_gb") or 0.0 for r in done), default=None),
            "gpu_mem_used_gb": max((r.get("gpu_mem_used_gb") or 0.0 for r in done), default=None),
            "adapters": dict(adapters) if adapters is not None else None,
            "anchors": dict(anchors) if anchors is not None else None,
            "critic_heldout_K": dict(heldout_k) if heldout_k is not None else None,
            "evals": dict(evals) if evals is not None else None,
            "checkpoint_round_trip": dict(round_trip) if round_trip is not None else None,
            "stopped": dict(stopped) if stopped is not None else None,
            "pilot_hours": pilot_seconds / 3600 if pilot_seconds is not None else None,
            "projection": proj, "hours": hours, "largest_n_b": proj["largest_n_b"],
            "hours_for_min_steps": proj["hours_for_min_steps"]}


def print_pilot(report: Mapping) -> None:
    def fmt(x, spec=".4g"):
        return "n/a" if x is None else format(x, spec)

    timings = ", ".join(f"{k} {v:.1f}s" for k, v in report["timings_mean_s"].items() if v)
    lines = ["", "=" * 100, f"Phase B pilot: policy steps {report['steps']}"]
    adapters = report.get("adapters") or {}
    policy, critic = adapters.get("policy"), adapters.get("critic")
    if policy:
        lines.append(f"  policy adapter {policy['adapter']!r} loaded from {policy['source']} (sha256 "
                     f"{policy['sha256'][:12]}, {policy['n_tensors']} tensors); KL(pi_theta || pi_K) at the fork "
                     f"{fmt(policy['kl_to_pi_K_at_fork'])}; vLLM's first adapter is the fork's file: "
                     f"{policy['vllm_first_adapter_is_the_fork_file']}")
    if critic:
        where = critic["checkpoint"] if critic["source"] == "sideways" else f"seed {critic['seed']}"
        sha = f", sha256 {critic['sha256'][:12]}" if critic.get("sha256") else ""
        lines.append(f"  critic adapter {critic['adapter']!r} + head ({critic['n_tensors']} tensors): "
                     f"{critic['source']} ({where}{sha}), LR {fmt(critic['lr'])}")
    elif adapters:
        lines.append("  no critic (b1)")
    anchors = report.get("anchors")
    if anchors:
        a1, a2, a3 = anchors["probe_D"], anchors["vllm_adapter"], anchors.get("sideways_critic")
        lines.append(f"  anchor 1, pi_K: probe_D {fmt(a1['measured'], '.6g')} vs the trunk's "
                     f"{fmt(a1['recorded'], '.6g')} (relative gap {fmt(a1['rel_diff'], '.2e')}, tolerance "
                     f"{a1['tol']}): {'ok' if a1['ok'] else 'FAILED'}")
        lines.append(f"  anchor 2, vLLM's adapter: {a2['n_tensors']} tensors, {a2['n_differences']} differ from the "
                     f"fork's: {'ok' if a2['ok'] else 'FAILED'}")
        if a3:
            lines.append(f"  anchor 3, the sideways critic: max |V(s_0) - A100's| {fmt(a3.get('max_abs_diff'), '.2e')} "
                         f"over {a3['n_prompts']} prompts (tolerance {a3['tol']}): {'ok' if a3['ok'] else 'FAILED'}")
        a4, a5 = anchors.get("prompt_rendering"), anchors.get("grader")
        if a4:
            lines.append(f"  anchor 4, prompt rendering: {a4['n_checked']} stored prompts ({a4['n_heldout_prompts']} "
                         f"held-out, {a4['n_probe_rows']} probe rows), {a4['n_differences']} render otherwise: "
                         f"{'ok' if a4['ok'] else 'FAILED'}")
        if a5:
            lines.append(f"  anchor 5, the grader: {a5['compared']} held-out completions regraded ({a5['skipped']} "
                         f"skipped, not ok), {a5['n_differences']} differ: {'ok' if a5['ok'] else 'FAILED'}")
    h2 = report.get("critic_heldout_K")
    if h2:
        ci = h2["ev_ci"]
        lines.append(f"  H2 at K: the {h2['critic']} critic{' after its warm-up' if h2['after_warmup'] else ''} on "
                     f"{h2['n_prompts']} held-out prompts x {h2['n_samples']}: EV {fmt(h2['ev'])} (95% CI "
                     f"{fmt(ci['low'])}..{fmt(ci['high'])}), bias {fmt(h2['bias'])}, noise ceiling "
                     f"{fmt(h2['noise_ceiling'])}")
    gap_stop = report["sampler_gap_stop"]
    lines += [f"  alpha per step: {[fmt(x) for x in report['alpha']]}",
              f"  sampler_gap per step (vLLM's LoRA serving): {[fmt(x) for x in report['sampler_gap']]}, mean "
              f"{fmt(report['sampler_gap_mean'])}",
              f"  |rho - 1| on the first minibatch: mean {[fmt(x) for x in report['rho_dev_mean']]}, max "
              f"{[fmt(x) for x in report['rho_dev_max']]}",
              f"  entropy per step: {[fmt(x) for x in report['entropy']]}",
              f"  C_b = {fmt(report['C_b'])}"]
    trip = report.get("checkpoint_round_trip")
    if trip:
        verdict = "identical" if trip["ok"] else (f"FAILED: identity {trip['identity']}; {trip['n_differences']} "
                                                  f"differences {trip['differences'][:5]}")
        lines.append(f"  checkpoint: resume/ at policy step {trip['step']} ({fmt(trip['size_gb'], '.2f')} GB) saved "
                     f"and loaded back through the resume path in {trip['seconds']:.1f} s: {verdict}")
    evals = report.get("evals")
    if evals:
        scores = {name: e.get("score") for name, e in (evals.get("summary") or {}).items()}
        lines.append(f"  evals at step {evals['step']} (limit {evals['limit']}, mean@{evals['samples_per_prompt']}): "
                     f"{scores} in {evals['t_eval_s']:.1f} s; MATH-500 alone {evals['math500']['t_s']:.1f} s "
                     f"(generation {fmt(evals['math500']['generation_s'], '.1f')} s)")
    t = report["phase_times_s"]
    lines += [f"  per step (mean): {timings}",
              "  phases (s): " + ", ".join(f"{k} {fmt(t[k], '.1f')}" for k in ("t_gen", "t_ref", "t_val", "t_pol",
                                                                                 "t_crit", "t_tea", "t_cb", "t_tn")),
              f"  peak memory: {fmt(report['peak_gpu_mem_gb'], '.1f')} GB training, "
              f"{fmt(report['gpu_mem_used_gb'], '.1f')} GB on the GPU",
              f"  t_step = {fmt(report['t_step_s'], '.1f')} s"]
    proj = report["projection"]
    if not proj["available"]:
        lines.append(f"  no projection: {proj['why']}")
    else:
        lines.append(f"  projection (decision 5, N_B {proj['n_b']}, ramp {proj['ramp_steps']}, margin "
                     f"{proj['margin']:.0%}; --hours {fmt(proj['hours'])} after the pilot): switch step "
                     f"{proj['t_switch_step_s']:.0f} s, b1 step ~{proj['t_b1_step_s']:.0f} s, ramp extra "
                     f"{proj['ramp_extra_s']:.0f} s, b3 extra {proj['b3_extra_s']:.0f} s, t_eval "
                     f"{fmt(proj['t_eval_s'], '.0f')} s, t_eval16 {fmt(proj['t_eval16_s'], '.0f')} s")
        if not proj["evals_included"]:
            lines.append("  (evals not measured at full size: they count as 0 h below; rerun with --pilot_eval full)")
        for i, st in enumerate(proj["stages"], 1):
            if st["stage"] == "pilot":
                lines.append(f"    {i}. {st['label']}: done ({fmt(st['hours'], '.2f')} h)")
                continue
            verdict = {None: "", True: "fits", False: "DOES NOT FIT"}[st["fits"]]
            total = f", running total {st['running_total']:.1f} h" if st.get("running_total") is not None else ""
            extra = f"; in order, these of its runs fit: {st['runs_that_fit']}" if st.get("runs_that_fit") else ""
            lines.append(f"    {i}. {st['label']}: {st['hours']:.1f} h{total}  {verdict}{extra}")
    if report["hours"] is not None and proj["available"]:
        largest = report["largest_n_b"]
        lines.append(f"  the primary stage alone within {report['hours']} h: the largest N_B >= the minimum is "
                     f"{largest if largest is not None else 'none'} (the minimum needs "
                     f"{fmt(report['hours_for_min_steps'], '.1f')} h)")
    if report.get("stopped"):
        lines.append(f"  STOPPED: {report['stopped'].get('reason')} at policy step {report['stopped'].get('step')}: "
                     f"{report['stopped']}")
    lines += ["  before the full runs, commit:",
              f"    configs/phaseB.yaml  train.sampler_gap_stop: {fmt(gap_stop, '.3g')}   (max("
              f"{report['gap_stop_floor']}, {report['gap_stop_factor']} x the mean sampler_gap "
              f"{fmt(report['sampler_gap_mean'])}))",
              "    constraints/rocm-phaseB.txt  (python scripts/freeze_env.py constraints/rocm-phaseB.txt)"]
    print("\n".join([*lines, "=" * 100, ""]), flush=True)


def finish_pilot(cfg: Mapping, run_dir: Path, trainer: PhaseB, hours: float | None, *,
                 round_trip: Mapping | None = None, stopped: Mapping | None = None, evals: Mapping | None = None,
                 pilot_seconds: float | None = None) -> dict:
    """pilot_report over the pilot's metrics rows: written to pilot_report.json and printed. A resumed pilot reports
    the anchors and H2 of the session that started it (run_meta keeps them)."""
    rows = [r for r in read_rows(run_dir / train_opsd.METRICS) if r.get("step", 0) > cfg["phaseB"]["fork_step"]]
    started = trainer.meta.get(STAGE) or {}
    report = pilot_report(cfg, rows, hours, adapters=trainer.adapters_info(rows), round_trip=round_trip,
                          stopped=stopped, anchors=trainer.anchors or started.get("anchors"),
                          heldout_k=trainer.heldout_K or started.get("critic_heldout_K"), evals=evals,
                          pilot_seconds=pilot_seconds)
    runmeta.atomic_write_json(run_dir / PILOT_REPORT, report)
    print_pilot(report)
    return report


# ------------------------------------------------------------------------------------------------- driver


def train(cfg: Mapping, *, config_path: str = DEFAULT_CONFIG, overrides: Sequence[str] = (),
          hf_repo: str | None = None, pilot: bool = False, pilot_eval: str | int = "full",
          hours: float | None = None, allow_env_change: bool = False, restart_from_k: bool = False) -> dict:
    """Run one Phase B branch, or resume it from run_dir/resume/. Returns totals (timing.json). ``pilot_eval``: the
    pilot's evals, "none", "full" or a number of examples per set (a smoke eval)."""
    validate_config(cfg)
    cfg = copy.deepcopy(dict(cfg))
    pb, tc = cfg["phaseB"], cfg["train"]
    if pilot:
        tc["eval_limit"] = None if pilot_eval in ("none", "full") else int(pilot_eval)
    n_steps = pb["pilot"]["steps"] if pilot else pb["steps"]
    branch, seed, K = pb["branch"], tc["seed"], pb["fork_step"]
    name = run_name(cfg)
    run_dir = run_dir_for(cfg, pilot)
    run_dir.mkdir(parents=True, exist_ok=True)
    check_run_dir(run_dir, cfg)
    hub = PhaseBHub(None if pilot else hf_repo, run_dir, f"{STAGE}/{name}")
    hub.check()
    pull_hub = train_critic.CriticHub(hf_repo)
    inputs = gather_inputs(cfg, pull_hub)
    pool, pool_stats = train_opsd.load_pool(cfg)
    probe_rows, probe_info = train_opsd.load_probe_file(cfg)
    chash = config_hash(cfg)
    git = runmeta.git_info()
    state = resume_point(run_dir, cfg, chash=chash, inputs=inputs, pool_stats=pool_stats, git=git)
    if restart_from_k and state is not None:
        raise ResumeError(f"--restart_from_k starts {name} over from K, but {run_dir / train_opsd.RESUME_DIR} holds a "
                          f"resume state (policy step {state['step']}): delete it to start over, or drop "
                          "--restart_from_k to resume")
    hub_copy = check_hub_copy(hub, run_dir, name, restart_from_k) if state is None else None
    start = int(state["step"]) if state else K
    history = train_opsd.start_history(run_dir, STAGE)
    env = runmeta.session_env()
    env_changes = (runmeta.check_session_env(history, env, allow=allow_env_change, where=str(run_dir))
                   if state is not None else [])
    previous = (((runmeta.read_run_meta(run_dir).get("stages") or {}).get(STAGE) or {}).get(STAGE) or {})
    carried = {key: previous[key] for key in CARRIED_META if state is not None and previous.get(key) is not None}
    if state is None and (run_dir / train_opsd.METRICS).exists():
        logger.warning("%s has outputs but no resume state: starting again from K=%d and replacing them", run_dir, K)
    reset_after(run_dir, start, fresh=state is None)

    meta = runmeta.collect(cfg, stage=STAGE, config_path=config_path, overrides=overrides, with_platform=False)
    meta.update(status="running", phaseB={
        "run_dir": train_opsd._rel(run_dir), "name": name, "branch": branch, "ramp_steps": pb["ramp_steps"],
        "ramp": variant(cfg), "seed": seed, "fork_step": K, "steps": n_steps, "pilot": pilot, "config_hash": chash,
        "hash_version": HASH_VERSION, "start_step": start, **inputs.record(), "pool": pool_stats,
        "probe_file": probe_info, "hf_path": hub.path_in_repo if hub.repo else None, "hub_copy": hub_copy,
        "ramp_constant": state.get("ramp_constant") if state else None, "non_finite_guard": True, **carried},
                resume_history=[*history, {"start_step": start, "commit": git.get("commit"), "dirty": git.get("dirty"),
                                           "started_at": meta["started_at"], "env": env,
                                           "allow_env_change": allow_env_change, "env_changes": env_changes,
                                           "restart_from_k": restart_from_k}])
    runmeta.write_stage_meta(run_dir, meta)
    wall = time.time()
    trainer, round_trip, evals = None, None, None
    try:
        with grading.GradingPool(cfg) as grader:
            llm = rollout.make_llm(cfg, enable_lora=True)
            model, vm = build_model(cfg, inputs, chplatform.device())
            trainer = PhaseB(cfg, run_dir, llm=llm, tokenizer=llm.get_tokenizer(), grader=grader, model=model, vm=vm,
                             inputs=inputs, pool=pool, pool_stats=pool_stats, chash=chash, hub=hub, git=git,
                             probe_rows=probe_rows, n_steps=n_steps, meta=meta, pilot=pilot, pull_hub=pull_hub)
            if state is not None:
                trainer.restore(run_dir / train_opsd.RESUME_DIR)  # a resume skips the anchors: run_meta has them
            else:
                trainer.check_anchors()  # before any generation or update
            totals = trainer.run(start)
            if pilot:
                round_trip = trainer.round_trip()  # before anything else touches the RNG
                if pilot_eval != "none":
                    evals = trainer.pilot_evals()
    except EarlyStopped as stop:
        meta.update(status="stopped", early_stop=stop.info, finished_at=runmeta.now_iso(),
                    platform=chplatform.platform_info())
        if pilot and trainer is not None:  # what the pilot measured up to the stop (the gap, |rho - 1|, ...)
            meta["pilot_report"] = finish_pilot(cfg, run_dir, trainer, hours, stopped=stop.info,
                                                pilot_seconds=time.time() - wall)
        runmeta.write_stage_meta(run_dir, meta)
        hub.push(f"phaseB {name} stopped at step {stop.info['step']}", include_resume=True)
        raise
    except BaseException as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:2000], finished_at=runmeta.now_iso(),
                    platform=chplatform.platform_info())
        if pilot and trainer is not None and isinstance(exc, TrunkError):  # e.g. an anchor: what it measured
            meta["pilot_report"] = finish_pilot(cfg, run_dir, trainer, hours, pilot_seconds=time.time() - wall,
                                                stopped={"reason": "refused", "error": str(exc)[:2000]})
        runmeta.write_stage_meta(run_dir, meta)
        hub.push(f"phaseB {name} failed", include_resume=False)
        raise

    seconds = totals.get("generation_seconds", 0.0)
    # this session's work, and the run's rollouts so far (warmup_rollouts and total_rollouts: from every session, so
    # B3's warm-up stays counted after a resume)
    entry = {"wall_seconds": round(time.time() - wall, 1), "start_step": start, "steps_done": totals.get("steps", 0),
             "rollouts": totals.get("rollouts", 0), "warmup_rollouts": trainer.warmup_rollouts,
             "total_rollouts": trainer.rollouts_total, "new_tokens": totals.get("new_tokens", 0),
             "generation_seconds": round(seconds, 1), "finished_at": runmeta.now_iso()}
    runmeta.update_timing(run_dir, STAGE, entry)
    meta.update(status="done", finished_at=entry["finished_at"], wall_seconds=entry["wall_seconds"],
                platform=chplatform.platform_info(), totals=entry)
    if pilot:
        meta["pilot_report"] = finish_pilot(cfg, run_dir, trainer, hours, round_trip=round_trip, evals=evals,
                                            pilot_seconds=time.time() - wall)
    runmeta.write_stage_meta(run_dir, meta)
    hub.push_meta(f"phaseB {name} done")  # the last step's push went out before the final status
    logger.info("Phase B %s: policy steps %d..%d done in %.1f min; outputs in %s", name, start + 1, K + n_steps,
                entry["wall_seconds"] / 60, run_dir)
    return totals


def pilot_eval_arg(text: str) -> str | int:
    """--pilot_eval: none, full, or a number of examples per eval set (a smoke eval)."""
    if text in ("none", "full"):
        return text
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected none, full or a number of examples, got {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"a number of examples must be >= 1, got {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scripts/train_ppo.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides, e.g. phaseB.steps=40")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config file (default {DEFAULT_CONFIG}; the switch "
                        "variant: configs/phaseB_switch.yaml)")
    parser.add_argument("--branch", choices=BRANCHES, required=True, help="b1 | b2 | b3 | b4 (phaseB.branch)")
    parser.add_argument("--seed", type=int, required=True, help="the trunk seed (train.seed): forks van-s<seed>")
    parser.add_argument("--hf_repo", default=None, help="private HF dataset repo: pull the trunk's and the critic's "
                        "files, push run_dir to phaseB/<run name>")
    parser.add_argument("--restart_from_k", action="store_true",
                        help="start over from K although the Hub holds this run (a fresh start is refused then); the "
                             "first push deletes the run's remote files")
    parser.add_argument("--pilot", action="store_true", help="phaseB.pilot.steps steps into phaseB.pilot_root, no "
                        "push; the anchors, H2, the evals and the projection of decision 5's stages")
    parser.add_argument("--hours", type=float, default=None,
                        help="pilot: the GPU hours left after the pilot, for decision 5's stages")
    parser.add_argument("--pilot_eval", type=pilot_eval_arg, default="full", metavar="{none,full,N}",
                        help="pilot: after its steps, the production eval (both sets, mean@4) and MATH-500 alone, "
                             "timed (full, the default); N examples per set (a smoke eval); or none")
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
    overrides = [*args.overrides, f"phaseB.branch={args.branch}", f"train.seed={args.seed}"]
    try:
        cfg = load_config(args.config, overrides)
        validate_config(cfg)
    except ConfigError as exc:
        parser.error(str(exc))
    try:
        runmeta.require_clean_tree(args.allow_dirty)
    except runmeta.DirtyTreeError as exc:
        logger.error("%s", exc)
        return 2
    try:
        train(cfg, config_path=args.config, overrides=overrides, hf_repo=args.hf_repo, pilot=args.pilot,
              pilot_eval=args.pilot_eval, hours=args.hours, allow_env_change=args.allow_env_change,
              restart_from_k=args.restart_from_k)
    except (ResumeError, TrunkError, runmeta.EnvChangeError, train_opsd.ProbeFileError,
            data.PoolFingerprintError) as exc:
        logger.error("%s", exc)
        return 2
    except EarlyStopped as exc:
        logger.error("%s", exc)
        return train_opsd.EXIT_EARLY_STOP
    return 0
