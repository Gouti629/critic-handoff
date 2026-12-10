"""Phase B: the PPO handoff from Phase A's OPSD fork at K (README, "Phase B").

Each vanilla Phase A trunk (<trunk_root>/van-s<seed>) forks at K = phaseB.fork_step into four branches, each trained
for N_B = phaseB.steps policy steps: rollout steps K .. K+N_B-1 produce policy steps K+1 .. K+N_B.
  b1  OPSD-continue: Phase A's vanilla OPSD step (train_opsd.Trainer's sample_batch / opsd_pass / opsd_update)
  b2  PPO + the sideways critic: its selected checkpoint at K (train_critic's output; weights only)
  b3  PPO + a fresh critic, first trained for 10 critic-only steps on frozen pi_K rollouts (rollout steps 100..109)
  b4  PPO + a fresh critic, no warm-up
Every branch starts from the fork's policy adapter with a fresh AdamW (Phase A's settings: warmup, then constant) and
samples Phase A's prompts with Phase A's rollout seeds, so the four branches of a seed share their first batch, and
probes as Phase A does (the trunk's probe set, the shared probe file).

One model holds the frozen bf16 base, the policy adapter "default" (vLLM is given it alone), a frozen copy of pi_K
("pi_K", for the KL to pi_K) and, for b2-b4, the critic: adapter "v" + value head (critic.ValueModel). PEFT's
set_adapter freezes every adapter but the active one: ValueModel.activated() and with_adapter() switch adapters and
restore requires_grad, and every training forward runs its backward under the same adapter (gradient checkpointing
recomputes the forward during backward).

A PPO step (rollout step s, producing policy step s+1, alpha = ppo.ramp_alpha(s+1, K, ramp_steps)):
  1. vLLM samples P x G with the current policy, graded (Trainer.sample_batch); the probes on Phase A's schedule
  2. no grad, before any update: the old log-probs from the training model (never vLLM's) and KL(pi_theta || pi_K),
     computed in the micro-batches the first epoch will use, so rho = 1 exactly on its first minibatch; V(s_t)
  3. ppo.gae twice: lambda_actor -> advantages, whitened over the batch's valid tokens; lambda_critic (1) -> the
     value targets, which are R at every valid token (checked)
  4. the first step only: the ramp constant C_b (ppo.ramp_constant over the first epoch's minibatches), stored
  5. epochs x prompt-grouped minibatches: the blended policy update (ppo.blended_backward with alpha and C_b; the
     teacher's logits only while alpha < 1), clip, AdamW; then a critic update on the same minibatch (value loss
     against R), clip, AdamW. ppo.check_rho on the first minibatch of the first epoch, before its update
  6. a sampler gap above train.sampler_gap_stop, a failed rho check or a non-finite loss or gradient norm stops the
     run with the state after s updates saved (taken before the step's first update): exit code 3
Outputs, resume and Hub pushes follow Phase A (README).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import logging
import math
import shutil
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
from critic_handoff.config import ConfigError, derive_seed, load_config, resolve_path
from critic_handoff.critic import HEAD_CONFIG, HEAD_WEIGHTS, ValueModel, _active_adapter, _lora_flags, _restore_flags
from critic_handoff.train_opsd import EarlyStopped, ResumeError, _timer, _write_parquet, read_rows, step_name

logger = logging.getLogger("phaseB")

DEFAULT_CONFIG = "configs/phaseB.yaml"
STAGE = "phaseB"
BRANCHES = ("b1", "b2", "b3", "b4")
PPO_BRANCHES = ("b2", "b3", "b4")
SIDEWAYS, WARMUP = "b2", "b3"  # the branch with the sideways critic; the branch whose fresh critic warms up first
POLICY = "default"  # PEFT's name: save_pretrained writes it at the directory root, where vLLM reads it
REF = "pi_K"  # a frozen copy of the fork policy
CRITICS_DIR = "critic"  # critic/step_XXXX/: ValueModel.save of the critic after XXXX policy steps
WARMUP_DIR = "warmup"  # b3: warmup/step_XXXX.parquet and warmup/metrics.jsonl
PILOT_REPORT = "pilot_report.json"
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
)


class TrunkError(ValueError):
    """The trunk, its fork state or the critic's files are missing or do not match this Phase B config."""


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

    def integer(where, key, low, prefix):
        value = where.get(key)
        if not (train_opsd._is_int(value) and value >= low):
            raise ConfigError(f"{prefix}.{key} must be an integer >= {low}, got {value!r}")

    def span(value, what):
        if not (isinstance(value, list) and len(value) == 2 and all(train_opsd._is_int(v) for v in value)
                and 0 <= value[0] <= value[1]):
            raise ConfigError(f"{what} must be [lo, hi] with 0 <= lo <= hi, got {value!r}")

    for key in ("fork_step", "steps", "ramp_steps", "eval_every"):
        integer(pb, key, 1, "phaseB")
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
    pp = pb.get("ppo")
    if not isinstance(pp, Mapping):
        raise ConfigError("phaseB.ppo must be a mapping (see configs/phaseB.yaml)")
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
    cc = pb.get("critic")
    if not isinstance(cc, Mapping):
        raise ConfigError("phaseB.critic must be a mapping (see configs/phaseB.yaml)")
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
    pilot = pb.get("pilot")
    if not isinstance(pilot, Mapping):
        raise ConfigError("phaseB.pilot must be a mapping (see configs/phaseB.yaml)")
    for key in ("steps", "runs", "min_steps"):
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


def run_name(cfg: Mapping) -> str:
    return f"{cfg['phaseB']['branch']}-s{cfg['train']['seed']}"


def trunk_name(cfg: Mapping) -> str:
    """The Phase A run this branch forks: van-s<seed> (van-tthink-s<seed> with train.teacher_thinking)."""
    return train_opsd.run_name(phase_a_part(cfg))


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
    if branch not in PPO_BRANCHES:
        return inputs
    cc = pb["critic"]
    critic_root = resolve_path(pb["critic_root"])
    selection_file = resolve_path(cc["selection"])
    if not selection_file.is_file():
        with contextlib.suppress(ValueError):  # a selection file outside critic_root has no Hub path to pull
            _pull(hub, selection_file.parent, critic_root, [selection_file.name])
    if not selection_file.is_file():
        raise TrunkError(f"refusing to start {branch}: the critic's LR selection {selection_file} is missing (the "
                         "critic pipeline writes it; pass --hf_repo to pull it)")
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    lr = float(selection["selected_lr"])
    inputs.critic_lr, inputs.selection_file, inputs.selection = lr, selection_file, dict(selection)
    if branch == SIDEWAYS:
        lo, hi = cc["window"]
        ckpt = (critic_root / trunk / f"w{lo}-{hi}" / train_critic.lr_name(lr) / train_critic.CHECKPOINTS /
                step_name(K))
        files = [ckpt / checkpoint.ADAPTER_WEIGHTS, ckpt / "adapter_config.json", ckpt / "value_head.safetensors",
                 ckpt / "value_head.json"]
        if not all(f.is_file() for f in files):
            _pull(hub, ckpt, critic_root, ["**"])
        if not all(f.is_file() for f in files):
            raise TrunkError(f"refusing to start b2: the sideways critic's checkpoint {ckpt} is missing (pass "
                             "--hf_repo to pull it)")
        inputs.critic_source, inputs.critic_dir, inputs.critic_sha256 = "sideways", ckpt, files_sha256(files)
    else:
        inputs.critic_source, inputs.critic_seed = "fresh", train_critic.lr_seed(tc["seed"], lr)
    return inputs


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
    """A Phase B run directory holds one branch of one trunk seed: refuse one whose run_meta names another."""
    stage = (runmeta.read_run_meta(run_dir).get("stages") or {}).get(STAGE)
    if not stage:
        return
    prev = stage.get(STAGE) or {}
    now = {"branch": cfg["phaseB"]["branch"], "seed": cfg["train"]["seed"], "trunk": trunk_name(cfg)}
    then = {key: prev.get(key) for key in now}
    if then != now:
        raise ResumeError(f"{run_dir} holds Phase B branch {then['branch']} of trunk {then['trunk']} (seed "
                          f"{then['seed']}); refusing to write branch {now['branch']} of {now['trunk']} (seed "
                          f"{now['seed']}) into it. Use another run_dir.")


def resume_point(run_dir: Path, cfg: Mapping, *, chash: str, inputs: Inputs, pool_stats: Mapping,
                 git: Mapping | None) -> dict | None:
    """The resume state's meta, or None without one. Raises ResumeError if it is not this run's: branch, seed, trunk,
    fork state, critic LR, source and weights, pool and config hash must match; the checkout rules are Phase A's. A
    resume/ that holds files but no state.json (written last) is incomplete: refused, never taken for a fresh start.
    PhaseB.restore refuses a state missing one of its parts."""
    path = run_dir / train_opsd.RESUME_DIR
    meta = checkpoint.read_state_meta(path)
    if meta is None:
        if path.is_dir() and any(path.iterdir()):
            raise ResumeError(f"refusing to resume from {path}: it has no {STATE_FILE}, which a complete state writes "
                              f"last. Delete {path.name}/ to start the branch over from K.")
        return None
    critic = inputs.critic_record() or {}
    expected = {"branch": cfg["phaseB"]["branch"], "seed": cfg["train"]["seed"], "trunk": inputs.trunk,
                "fork_step": cfg["phaseB"]["fork_step"], "fork_adapter_sha256": inputs.fork_adapter_sha256,
                "fork_state_sha256": inputs.fork_state_sha256,
                "critic_lr": critic.get("lr"), "critic_source": critic.get("source"),
                "critic_sha256": critic.get("sha256"), "pool_fingerprint": pool_stats["fingerprint"],
                "hash_version": HASH_VERSION, "config_hash": chash}
    diffs = [f"{key}: saved {meta.get(key)!r}, now {value!r}" for key, value in expected.items()
             if meta.get(key) != value]
    if diffs:
        raise ResumeError(f"refusing to resume from {run_dir / train_opsd.RESUME_DIR}: {'; '.join(diffs)}. A resume "
                          "continues the same branch of the same trunk with the same critic and every setting outside "
                          "train_ppo.OPERATIONAL_KEYS. Use a new run_dir, or delete resume/ to start over.")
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
                 pilot: bool = False):
        import pyarrow.parquet as pq

        super().__init__(cfg, run_dir, llm=llm, tokenizer=tokenizer, grader=grader, model=model, pool=pool,
                         pool_stats=pool_stats, chash=chash, hub=hub, git=git, probe_rows=probe_rows)
        self.pb, self.pp, self.cc = cfg["phaseB"], cfg["phaseB"]["ppo"], cfg["phaseB"]["critic"]
        self.branch, self.K, self.n_steps = self.pb["branch"], self.pb["fork_step"], n_steps
        self.last = self.K + n_steps
        self.inputs, self.vm, self.meta, self.pilot = inputs, vm, meta, pilot
        self.save_adapters = [POLICY]  # vLLM, adapters/ and resume/ get the policy alone
        self.params = adapter_parameters(model, POLICY)
        self.optimizer, self.scheduler = train_opsd.make_optimizer(cfg, self.params)
        self.budget = train_critic.TokenBudget(self.cc["micro_batch_tokens"], self.cc["min_micro_batch_tokens"])
        self.critic_optimizer = self.critic_scheduler = None
        if vm is not None:
            self.critic_optimizer, self.critic_scheduler = train_critic.make_optimizer({"critic": self.cc}, vm,
                                                                                         inputs.critic_lr)
        self.C: float | None = None  # the ramp constant C_b, measured on the first batch
        self.C_info: dict | None = None
        self.warmup_done = self.branch != WARMUP
        # the run's rollouts so far (resume states carry them): B3's warm-up, and every completed step's, warm-up
        # included (Fig 2 charges B3 for its warm-up)
        self.warmup_rollouts = self.rollouts_total = 0
        self.probe_set = pq.read_table(inputs.trunk_dir / train_opsd.PROBE_SET).to_pylist()  # the trunk's
        self.eval_at = set() if pilot else set(eval_steps(cfg, n_steps))
        self.totals.update(rollouts=0, warmup_rollouts=0)  # this session's

    # -- state

    def state_meta(self, step: int) -> dict:
        critic = self.inputs.critic_record() or {}
        return {"step": step, "branch": self.branch, "seed": self.seed, "trunk": self.inputs.trunk,
                "fork_step": self.K, "fork_adapter_sha256": self.inputs.fork_adapter_sha256,
                "fork_state_sha256": self.inputs.fork_state_sha256,
                "critic_lr": critic.get("lr"), "critic_source": critic.get("source"),
                "critic_sha256": critic.get("sha256"), "pool_fingerprint": self.pool_stats["fingerprint"],
                "pool_fingerprint_v2": self.pool_stats.get("fingerprint_v2"), "config_hash": self.chash,
                "hash_version": HASH_VERSION, "C_b": self.C, "ramp_constant": self.C_info,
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
        """Add fields to this run's phaseB block in run_meta.json now (C_b, warm-up)."""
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
        """Phase A's stop (b1's guards call it directly), with the branch in the metrics row."""
        super().stop_before_update(s, items, probe, n_batches, info, why, **{"branch": self.branch, **fields})

    # -- passes

    def probe_now(self, items: Sequence[Mapping], s: int, timings: Counter) -> dict:
        if s % self.tc["probe_every"] != 0:
            return self.no_probe()
        with _timer(timings, "probe", sync=self.cuda):
            return self.probes(items, s)

    def reference_pass(self, items: Sequence[Mapping], groups: Sequence[Sequence[int]], *, old_logprobs: bool) -> dict:
        """No grad, before the step's update, in the micro-batches of ``groups`` (the first epoch's minibatches, formed
        as policy_backward forms them, so the first minibatch's rho is exactly 1): per item ``kl_ref`` =
        KL(pi_theta || pi_K) per position and, with ``old_logprobs``, ``old_logprob`` = log pi_theta(y_t) of the
        sampled tokens (ppo.token_logprobs, as blended_backward computes it), also stored as logp_s (the sampler
        gap). Returns the token-mean KL."""
        total, count = 0.0, 0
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
                with with_adapter(self.model, REF):
                    ref, _ = train_opsd.policy_logits(self.model, s_prompts, completions, adapter=True, grad=False)
                D, _ = scoring.per_token_fkl(ref, cur, mask, chunk_size=chunk)  # KL(cur || ref)
                Dn = D.cpu().numpy()
                for j, it in enumerate(sub):
                    n = len(it["completion_token_ids"])
                    it["kl_ref"] = Dn[j, :n].copy()
                    if lp is not None:
                        it["old_logprob"] = lp[j, :n].astype(np.float32)
                        it["logp_s"] = it["old_logprob"]
                total += float(D.sum())
                count += int(mask.sum())
                del cur, ref, D, mask
        self.model.eval()
        return {"kl_to_pi_K": total / count if count else None}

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
        (train_critic.minibatch_backward) trains on R. The actor's advantages are never the critic's targets."""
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
        normalization, clip, the non-finite guards, AdamW), plus the KL to pi_K before the update."""
        timings, started = self.begin()
        items, sampled = self.sample_batch(s, timings)
        probe = self.probe_now(items, s, timings)
        with _timer(timings, "old_logprobs", sync=self.cuda):
            ref = self.reference_pass(items, [list(range(len(items)))], old_logprobs=False)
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
        row = {"step": s + 1, "rollout_step": s, "branch": self.branch, "seed": self.seed, "alpha": None,
               "lr": lr, **summary, "grad_norm_preclip": norm, "clipped": norm > self.tc["grad_clip"],
               "kl_to_pi_K": ref["kl_to_pi_K"], **probe, "n_micro_batches": opsd["n_micro_batches"],
               "micro_batch_tokens": self.tc["micro_batch_tokens"]}
        data.append_jsonl(self.run_dir / train_opsd.TOP_TOKENS, [{
            "step": s + 1, "rollout_step": s,
            "tokens": train_opsd.top_tokens(items, self.tok, self.tc["top_tokens"], self.tc["top_tokens_context"])}])
        return self.finish(s, items, sampled, row, timings, started, alpha=None)

    def ppo_step(self, s: int) -> dict:
        """B2-B4: one PPO step (module docstring)."""
        tc, pp, cc = self.tc, self.pp, self.cc
        step = s + 1
        alpha = ppo.ramp_alpha(step, self.K, self.pb["ramp_steps"])
        timings, started = self.begin()
        items, sampled = self.sample_batch(s, timings)
        probe = self.probe_now(items, s, timings)
        groups0 = train_critic.prompt_minibatches(items, pp["minibatches"], minibatch_seed(self.seed, s, 0))
        with _timer(timings, "old_logprobs", sync=self.cuda):
            ref = self.reference_pass(items, groups0, old_logprobs=True)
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
        adv = self.advantages(items)
        measured = None
        if self.C is None:  # the first Phase B batch: C_b, before any policy update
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
        row = {"step": step, "rollout_step": s, "branch": self.branch, "seed": self.seed, "alpha": alpha,
               "C_b": self.C, **({"ramp_constant": measured} if measured else {}),
               "lr": lrs[0] if lrs else None, "lrs": lrs, "lr_critic": lrs_critic[0] if lrs_critic else None,
               **batch_stats(items), **probe, "kl_to_pi_K": ref["kl_to_pi_K"],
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
        return self.finish(s, items, sampled, row, timings, started, alpha=alpha)

    def finish(self, s: int, items: Sequence[Mapping], sampled: Mapping, row: dict, timings: Counter,
               started: float, alpha: float | None) -> dict:
        """Rollouts parquet, checkpoints (policy adapter in vLLM's format, critic), evals, the metrics row, resume
        states and Hub pushes of policy step s+1."""
        step, run_dir = s + 1, self.run_dir
        memory = train_opsd.gpu_memory() if self.cuda else {"peak_gpu_mem_gb": None, "gpu_mem_used_gb": None}
        _write_parquet(rollout_rows(items, arm=self.arm, seed=self.seed, s=s, branch=self.branch, alpha=alpha,
                                    adapter_id=sampled["adapter_id"], temperature=self.cfg["sampling"]["temperature"]),
                       rollout_schema(), run_dir / train_opsd.ROLLOUTS_DIR / f"{step_name(s)}.parquet")
        if step % self.tc["checkpoint_every"] == 0 or step in self.eval_at or step == self.last:
            with _timer(timings, "save"):
                checkpoint.save_adapter(self.model, run_dir / train_opsd.ADAPTERS_DIR / step_name(step),
                                        selected_adapters=[POLICY])
                if self.vm is not None:
                    checkpoint.write_dir_atomic(run_dir / CRITICS_DIR / step_name(step), self.vm.save)
        if step in self.eval_at:
            with _timer(timings, "eval"):
                self.evaluate(step)
        self.rollouts_total += len(items)  # before the row and the state: both count this step
        row.update(**train_opsd.truncation_counts(items, self.cfg["sampling"]["max_new_tokens"]),
                   rollouts_total=self.rollouts_total,
                   new_tokens=sampled["generation"]["new_tokens"],
                   new_tokens_per_s=sampled["generation"]["new_tokens_per_s"], grading=sampled["grading"], **memory,
                   adapter_id=sampled["adapter_id"], rollout_sha=rollout.rollout_sha(items),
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
            keep = [r for r in read_rows(run_dir / train_opsd.METRICS) if r.get("step") != step]
            train_opsd._rewrite_rows(run_dir / train_opsd.METRICS, [*keep, row])
        self.totals["rollouts"] += len(items)
        return row

    def log_step(self, row: Mapping) -> None:
        def fmt(x):
            return "n/a" if x is None else f"{x:.4g}"

        logger.info("step %d/%d [%s s%d] alpha %s reward %s gap %s KL(pi_K) %s loss_ppo %s loss_opsd %s grad %s value "
                    "loss %s (%.1fs, peak %s GB)", row["step"], self.last, self.branch, self.seed,
                    fmt(row.get("alpha")), fmt(row.get("reward_mean")), fmt(row.get("sampler_gap")),
                    fmt(row.get("kl_to_pi_K")), fmt(row.get("loss_ppo")), fmt(row.get("loss_opsd", row.get("loss"))),
                    fmt(row.get("grad_norm_preclip")), fmt(row.get("value_loss")), row["wall_seconds"],
                    row.get("peak_gpu_mem_gb"))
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


# ----------------------------------------------------------------------------------------------- the pilot


def pilot_report(cfg: Mapping, rows: Sequence[Mapping], hours: float | None, *, adapters: Mapping | None = None,
                 round_trip: Mapping | None = None, stopped: Mapping | None = None) -> dict:
    """What the pilot measured (``rows``: its metrics rows, a stop's row included), and what comes out of it:
    - the projection: hours for phaseB.pilot.runs runs x phaseB.steps steps at the mean step time of the completed
      steps plus phaseB.pilot.margin, and the largest N_B >= phaseB.pilot.min_steps that fits ``hours`` (capped
      where B3's warm-up prompts begin);
    - Phase B's train.sampler_gap_stop = max(gap_stop_floor, gap_stop_factor x the mean sampler gap of its steps),
      to commit to configs/phaseB.yaml before the full runs."""
    pb, pc = cfg["phaseB"], cfg["phaseB"]["pilot"]
    done = [r for r in rows if "early_stop" not in r]
    t_step = float(np.mean([r["wall_seconds"] for r in done])) if done else None
    per_step = t_step * (1.0 + pc["margin"]) if t_step else None
    gaps = [r["sampler_gap"] for r in rows if r.get("sampler_gap") is not None]
    gap_mean = float(np.mean(gaps)) if gaps else None
    out = {"steps": [r["step"] for r in rows], "alpha": [r.get("alpha") for r in rows], "t_step_s": t_step,
           "timings_mean_s": ({k: float(np.mean([r["timings"].get(k, 0.0) for r in done])) for k in TIMING_KEYS}
                              if done else {}),
           "sampler_gap": [r.get("sampler_gap") for r in rows], "sampler_gap_mean": gap_mean,
           "sampler_gap_stop": (max(pc["gap_stop_floor"], pc["gap_stop_factor"] * gap_mean)
                                if gap_mean is not None else None),
           "gap_stop_floor": pc["gap_stop_floor"], "gap_stop_factor": pc["gap_stop_factor"],
           "rho_dev_mean": [r.get("rho_dev_mean") for r in rows], "rho_dev_max": [r.get("rho_dev_max") for r in rows],
           "C_b": next((r["C_b"] for r in rows if r.get("C_b") is not None), None),
           "peak_gpu_mem_gb": max((r.get("peak_gpu_mem_gb") or 0.0 for r in done), default=None),
           "gpu_mem_used_gb": max((r.get("gpu_mem_used_gb") or 0.0 for r in done), default=None),
           "adapters": dict(adapters) if adapters is not None else None,
           "checkpoint_round_trip": dict(round_trip) if round_trip is not None else None,
           "stopped": dict(stopped) if stopped is not None else None,
           "runs": pc["runs"], "n_b": pb["steps"], "margin": pc["margin"],
           "projected_hours": pc["runs"] * pb["steps"] * per_step / 3600 if per_step else None,
           "hours": hours, "largest_n_b": None, "hours_for_min_steps": None}
    if per_step:
        out["hours_for_min_steps"] = pc["runs"] * pc["min_steps"] * per_step / 3600
        if hours is not None:
            cap = pb["warmup_rollout_steps"][0] - pb["fork_step"]
            fit = min(int(hours * 3600 // (pc["runs"] * per_step)), cap)
            out["largest_n_b"] = fit if fit >= pc["min_steps"] else None
    return out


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
    gap_stop = report["sampler_gap_stop"]
    lines += [f"  alpha per step: {[fmt(x) for x in report['alpha']]}",
              f"  sampler_gap per step (vLLM's LoRA serving): {[fmt(x) for x in report['sampler_gap']]}, mean "
              f"{fmt(report['sampler_gap_mean'])}",
              f"  |rho - 1| on the first minibatch: mean {[fmt(x) for x in report['rho_dev_mean']]}, max "
              f"{[fmt(x) for x in report['rho_dev_max']]}",
              f"  C_b = {fmt(report['C_b'])}"]
    trip = report.get("checkpoint_round_trip")
    if trip:
        verdict = "identical" if trip["ok"] else (f"FAILED: identity {trip['identity']}; {trip['n_differences']} "
                                                  f"differences {trip['differences'][:5]}")
        lines.append(f"  checkpoint: resume/ at policy step {trip['step']} ({fmt(trip['size_gb'], '.2f')} GB) saved "
                     f"and loaded back through the resume path in {trip['seconds']:.1f} s: {verdict}")
    lines += [f"  per step (mean): {timings}",
              f"  peak memory: {fmt(report['peak_gpu_mem_gb'], '.1f')} GB training, "
              f"{fmt(report['gpu_mem_used_gb'], '.1f')} GB on the GPU",
              f"  t_step = {fmt(report['t_step_s'], '.1f')} s",
              f"  projected: {report['runs']} runs x {report['n_b']} steps x t_step x {1 + report['margin']:.2f} = "
              f"{fmt(report['projected_hours'], '.1f')} h"]
    if report["hours"] is not None:
        largest = report["largest_n_b"]
        lines.append(f"  within {report['hours']} h: the largest N_B >= the minimum is "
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
                 round_trip: Mapping | None = None, stopped: Mapping | None = None) -> dict:
    """pilot_report over the pilot's metrics rows: written to pilot_report.json and printed."""
    rows = [r for r in read_rows(run_dir / train_opsd.METRICS) if r.get("step", 0) > cfg["phaseB"]["fork_step"]]
    report = pilot_report(cfg, rows, hours, adapters=trainer.adapters_info(rows), round_trip=round_trip,
                          stopped=stopped)
    runmeta.atomic_write_json(run_dir / PILOT_REPORT, report)
    print_pilot(report)
    return report


# ------------------------------------------------------------------------------------------------- driver


def train(cfg: Mapping, *, config_path: str = DEFAULT_CONFIG, overrides: Sequence[str] = (),
          hf_repo: str | None = None, pilot: bool = False, pilot_eval_limit: int | None = None,
          hours: float | None = None, allow_env_change: bool = False) -> dict:
    """Run one Phase B branch, or resume it from run_dir/resume/. Returns totals (timing.json)."""
    validate_config(cfg)
    cfg = copy.deepcopy(dict(cfg))
    pb, tc = cfg["phaseB"], cfg["train"]
    if pilot:
        tc["eval_limit"] = pilot_eval_limit
    n_steps = pb["pilot"]["steps"] if pilot else pb["steps"]
    branch, seed, K = pb["branch"], tc["seed"], pb["fork_step"]
    name = run_name(cfg)
    run_dir = run_dir_for(cfg, pilot)
    run_dir.mkdir(parents=True, exist_ok=True)
    check_run_dir(run_dir, cfg)
    hub = train_opsd.Hub(None if pilot else hf_repo, run_dir, f"{STAGE}/{name}")
    hub.check()
    inputs = gather_inputs(cfg, train_critic.CriticHub(hf_repo))
    pool, pool_stats = train_opsd.load_pool(cfg)
    probe_rows, probe_info = train_opsd.load_probe_file(cfg)
    chash = config_hash(cfg)
    git = runmeta.git_info()
    state = resume_point(run_dir, cfg, chash=chash, inputs=inputs, pool_stats=pool_stats, git=git)
    start = int(state["step"]) if state else K
    history = train_opsd.start_history(run_dir, STAGE)
    env = runmeta.session_env()
    env_changes = (runmeta.check_session_env(history, env, allow=allow_env_change, where=str(run_dir))
                   if state is not None else [])
    if state is None and (run_dir / train_opsd.METRICS).exists():
        logger.warning("%s has outputs but no resume state: starting again from K=%d and replacing them", run_dir, K)
    reset_after(run_dir, start, fresh=state is None)

    meta = runmeta.collect(cfg, stage=STAGE, config_path=config_path, overrides=overrides, with_platform=False)
    meta.update(status="running", phaseB={
        "run_dir": train_opsd._rel(run_dir), "branch": branch, "seed": seed, "fork_step": K, "steps": n_steps,
        "pilot": pilot, "config_hash": chash, "hash_version": HASH_VERSION, "start_step": start, **inputs.record(),
        "pool": pool_stats, "probe_file": probe_info, "hf_path": hub.path_in_repo if hub.repo else None,
        "ramp_constant": state.get("ramp_constant") if state else None},
                resume_history=[*history, {"start_step": start, "commit": git.get("commit"), "dirty": git.get("dirty"),
                                           "started_at": meta["started_at"], "env": env,
                                           "allow_env_change": allow_env_change, "env_changes": env_changes}])
    runmeta.write_stage_meta(run_dir, meta)
    wall = time.time()
    trainer, round_trip = None, None
    try:
        with grading.GradingPool(cfg) as grader:
            llm = rollout.make_llm(cfg, enable_lora=True)
            model, vm = build_model(cfg, inputs, chplatform.device())
            trainer = PhaseB(cfg, run_dir, llm=llm, tokenizer=llm.get_tokenizer(), grader=grader, model=model, vm=vm,
                             inputs=inputs, pool=pool, pool_stats=pool_stats, chash=chash, hub=hub, git=git,
                             probe_rows=probe_rows, n_steps=n_steps, meta=meta, pilot=pilot)
            if state is not None:
                trainer.restore(run_dir / train_opsd.RESUME_DIR)
            totals = trainer.run(start)
            if pilot:
                round_trip = trainer.round_trip()  # before anything else touches the RNG
                if pilot_eval_limit:
                    trainer.evaluate(trainer.last)
    except EarlyStopped as stop:
        meta.update(status="stopped", early_stop=stop.info, finished_at=runmeta.now_iso(),
                    platform=chplatform.platform_info())
        if pilot and trainer is not None:  # what the pilot measured up to the stop (the gap, |rho - 1|, ...)
            meta["pilot_report"] = finish_pilot(cfg, run_dir, trainer, hours, stopped=stop.info)
        runmeta.write_stage_meta(run_dir, meta)
        hub.push(f"phaseB {name} stopped at step {stop.info['step']}", include_resume=True)
        raise
    except BaseException as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:2000], finished_at=runmeta.now_iso(),
                    platform=chplatform.platform_info())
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
        meta["pilot_report"] = finish_pilot(cfg, run_dir, trainer, hours, round_trip=round_trip)
    runmeta.write_stage_meta(run_dir, meta)
    hub.push_meta(f"phaseB {name} done")  # the last step's push went out before the final status
    logger.info("Phase B %s: policy steps %d..%d done in %.1f min; outputs in %s", name, start + 1, K + n_steps,
                entry["wall_seconds"] / 60, run_dir)
    return totals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scripts/train_ppo.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides, e.g. phaseB.steps=40")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config file (default {DEFAULT_CONFIG})")
    parser.add_argument("--branch", choices=BRANCHES, required=True, help="b1 | b2 | b3 | b4 (phaseB.branch)")
    parser.add_argument("--seed", type=int, required=True, help="the trunk seed (train.seed): forks van-s<seed>")
    parser.add_argument("--hf_repo", default=None, help="private HF dataset repo: pull the trunk's and the critic's "
                        "files, push run_dir to phaseB/<branch>-s<seed>")
    parser.add_argument("--pilot", action="store_true", help="phaseB.pilot.steps steps into phaseB.pilot_root, no "
                        "push, no evals; prints the timings and the projection")
    parser.add_argument("--hours", type=float, default=None, help="pilot: the GPU hours for the full runs")
    parser.add_argument("--pilot_eval_limit", type=int, default=None, help="pilot: a smoke eval of this many examples")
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
              pilot_eval_limit=args.pilot_eval_limit, hours=args.hours, allow_env_change=args.allow_env_change)
    except (ResumeError, TrunkError, runmeta.EnvChangeError, train_opsd.ProbeFileError,
            data.PoolFingerprintError) as exc:
        logger.error("%s", exc)
        return 2
    except EarlyStopped as exc:
        logger.error("%s", exc)
        return train_opsd.EXIT_EARLY_STOP
    return 0
