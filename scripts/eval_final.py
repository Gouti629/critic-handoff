#!/usr/bin/env python
"""Phase B's final evals (v1.4 decision 3): MATH-500 at mean@16, all on one platform (the MI300X).

  python scripts/eval_final.py --seeds 0 1 [--hf_repo USER/REPO] [--config configs/phaseB.yaml] [--dry_run]
  python scripts/eval_final.py --standard [--hf_repo USER/REPO]    (the base model: both sets, mean@4)

Targets, in order:
  base               the base model, no adapter
  pi_K/<trunk>       each seed's pi_K: the trunk's fork adapter (<trunk_root>/<trunk>/fork_step00K0/adapter)
  <run>/step_XXXX    each Phase B run's adapters at K+20 (K + phaseB.eval_always) and at its last step K+N_B, N_B
                     read from the run's run_meta (the budget gate may have lowered it). Runs: b1, b2-b4 of the ramp
                     (configs/phaseB.yaml's ramp_steps) and of the switch, for every seed; a run that is not under
                     phaseB.out_root (nor on the Hub, with --hf_repo), or still running, or failed, is left out.
                     An unstable run (v1.5: stopped for a non-finite reason, train_ppo.NON_FINITE_REASONS) is evaluated
                     with its last policy carried forward: at each point it did not reach, its stopped policy
                     (adapters/step_<state_step>, checked against the sha256 its stop recorded). A run stopped for any
                     other reason (the sampler gap, the rho check) is noted, "fix and resume", and not evaluated
A target's row records the points it stands for ("points": {"K+20": step, "K+N_B": step}: the steps of the run's
own K and N_B; one target can stand for both), whether it is a carried-forward policy, and the run's stop.
Each target is evaluated by evaluation.eval_checkpoint with this config's sampling and grader and
phaseB.final_eval's samples_per_prompt and sets: one row per target in <final_eval.out_root>/evals_final.jsonl (the
run, step, adapter path and sha256, settings, summary) and the per-problem results (quick_eval_*.json) under
<final_eval.out_root>/<target>/, pushed to the Hub at phaseB_final/ after each target. A target already in
evals_final.jsonl with the same settings is skipped. An adapter whose sha256 differs from the one recorded for it (a
run's metrics row of that step, adapter_sha256; pi_K: the fork_adapter_sha256 the seed's Phase B runs recorded, else
the trunk's adapter_id at rollout step K) is refused (exit 2).
--standard evaluates the base model with the production eval instead (eval.samples_per_prompt, every set of
eval.config: both sets, mean@4), once on the platform, as its step-0 line: target base@standard.
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from critic_handoff import data, evaluation, grading, rollout, runmeta, train_critic, train_opsd, train_ppo
from critic_handoff import platform as chplatform
from critic_handoff.config import ConfigError, load_config, resolve_path

logger = logging.getLogger("eval_final")

DEFAULT_CONFIG = "configs/phaseB.yaml"
STAGE = "phaseB_final"
EVALS_FINAL = "evals_final.jsonl"
HUB_PATH = "phaseB_final"


class FinalEvalError(RuntimeError):
    """A target cannot be evaluated as asked: an adapter that is not the one its run recorded, or no record of it."""


@dataclass
class Target:
    """One eval: the base model, a seed's pi_K, or one Phase B run's adapter at one policy step, standing for the
    analysis points of ``points``."""

    id: str  # base | base@standard | pi_K/<trunk> | <run>/step_XXXX: also its folder under final_eval.out_root
    kind: str  # base | pi_K | run
    adapter: Path | None = None
    expected_sha256: str | None = None  # what was recorded for this adapter
    recorded_in: str | None = None
    seed: int | None = None
    trunk: str | None = None
    run: str | None = None
    branch: str | None = None
    variant: str | None = None
    step: int | None = None  # the policy step evaluated (pi_K: K)
    points: dict | None = None  # point (K, K+20, K+N_B) -> the step it stands for, from the run's own K and N_B
    fork_step: int | None = None
    n_b: int | None = None
    carried_forward: bool = False  # an unstable run's stopped policy, standing for a later point
    stopped_at: int | None = None  # an unstable run: its state_step (the policy its stop saved)
    stop_reason: str | None = None

    def record(self) -> dict:
        return {"target": self.id, "kind": self.kind, "seed": self.seed, "trunk": self.trunk, "run": self.run,
                "branch": self.branch, "variant": self.variant, "step": self.step, "points": self.points,
                "fork_step": self.fork_step, "n_b": self.n_b, "carried_forward": self.carried_forward,
                "stopped_at": self.stopped_at, "stop_reason": self.stop_reason,
                "adapter": train_opsd._rel(self.adapter) if self.adapter is not None else None,
                "expected_sha256": self.expected_sha256, "recorded_in": self.recorded_in}


def settings(cfg: Mapping, standard: bool) -> dict:
    """What an eval of this script measures: phaseB.final_eval's samples and sets, or with ``standard`` the production
    eval's (eval.samples_per_prompt, every set); this config's sampling and model revision."""
    fe = cfg["phaseB"]["final_eval"]
    return {"standard": standard,
            "samples_per_prompt": cfg["eval"]["samples_per_prompt"] if standard else fe["samples_per_prompt"],
            "sets": None if standard else list(fe["sets"]), "limit": None, "sampling": dict(cfg["sampling"]),
            "model": cfg["model"]["name"], "model_revision": cfg["model"]["revision"]}


def same_eval(row: Mapping, target_id: str, setting: Mapping) -> bool:
    """A row of evals_final.jsonl that already evaluated this target with these settings."""
    return row.get("target") == target_id and row.get("settings") == dict(setting)


def run_configs(cfg: Mapping, seed: int) -> list[dict]:
    """The Phase B run configs of one seed: b1 (configs/phaseB.yaml's ramp), b2-b4 with this config's ramp and with
    the switch (ramp_steps 1); b1 has no switch."""
    pb = cfg["phaseB"]
    out = []
    for branch in train_ppo.BRANCHES:
        for ramp in dict.fromkeys((pb["ramp_steps"], 1)):
            if branch == "b1" and ramp != train_ppo.PRIMARY_RAMP_STEPS:
                continue
            out.append({**cfg, "phaseB": {**pb, "branch": branch, "ramp_steps": ramp},
                        "train": {**cfg["train"], "seed": seed}})
    return out


def _pull(hub: train_critic.CriticHub | None, local: Path, root: Path, include: Sequence[str]) -> None:
    if hub is not None and hub.repo and include:
        try:
            hub.pull(local, root, list(include))
        except RuntimeError as exc:  # nothing there: the caller decides what a missing file means
            logger.warning("%s", exc)


def stage_meta(run_dir: Path) -> dict:
    return (runmeta.read_run_meta(run_dir).get("stages") or {}).get(train_ppo.STAGE) or {}


def points_of(eval_always: Sequence[int], K: int, n_b: int) -> dict[str, int]:
    """The analysis points of a run and the steps they stand for: K + each of phaseB.eval_always up to N_B (K+20),
    and K+N_B."""
    return {**{f"K+{a}": K + a for a in eval_always if a <= n_b}, "K+N_B": K + n_b}


def run_targets(cfg: Mapping, seed: int, hub: train_critic.CriticHub | None) -> tuple[list[Target], list[str]]:
    """One seed's Phase B runs at K+20 and K+N_B, pulled from the Hub if they are not here: a done run's adapters at
    those steps; an unstable run's adapters at the points it reached and, for the others, its stopped policy carried
    forward. Returns the targets and notes on the runs left out (not found, not done, stopped to be fixed)."""
    out_root = resolve_path(cfg["phaseB"]["out_root"])
    targets, notes = [], []
    for rc in run_configs(cfg, seed):
        name = train_ppo.run_name(rc)
        run_dir = out_root / name
        if not (run_dir / runmeta.RUN_META).is_file():
            _pull(hub, run_dir, out_root, [runmeta.RUN_META, train_opsd.METRICS])
        stage = stage_meta(run_dir)
        pb = stage.get(train_ppo.STAGE) or {}
        stop = stage.get("early_stop") or {}
        if not stage:
            notes.append(f"{name}: not found")
            continue
        if pb.get("pilot"):
            notes.append(f"{name}: a pilot")
            continue
        if stage.get("status") == "stopped" and stop.get("reason") not in train_ppo.NON_FINITE_REASONS:
            notes.append(f"{name}: stopped for {stop.get('reason')} at policy step {stop.get('step')}: fix and resume")
            continue
        if stage.get("status") not in ("done", "stopped"):
            notes.append(f"{name}: not done (status {stage.get('status')!r})")
            continue
        K, n_b = int(pb["fork_step"]), int(pb["steps"])
        stopped_at = int(stop["state_step"]) if stage.get("status") == "stopped" else None
        by_policy: dict[int, dict[str, int]] = {}
        for point, step in points_of(rc["phaseB"]["eval_always"], K, n_b).items():
            policy = step if stopped_at is None or stopped_at >= step else stopped_at
            by_policy.setdefault(policy, {})[point] = step
        rows = {r.get("step"): r for r in train_opsd.read_rows(run_dir / train_opsd.METRICS)}
        for policy, points in sorted(by_policy.items()):
            carried = any(step > policy for step in points.values())
            if carried:  # the policy the stop saved, checked against the sha256 the stop recorded
                record = stop.get("policy") or {}
                adapter = run_dir / record.get("path", f"{train_opsd.ADAPTERS_DIR}/{train_opsd.step_name(policy)}")
                expected, recorded_in = record.get("sha256"), f"{train_opsd._rel(run_dir / runmeta.RUN_META)} " \
                                                              "(early_stop.policy.sha256)"
            else:
                adapter = run_dir / train_opsd.ADAPTERS_DIR / train_opsd.step_name(policy)
                expected = (rows.get(policy) or {}).get("adapter_sha256")
                recorded_in = f"{train_opsd._rel(run_dir / train_opsd.METRICS)} (step {policy}, adapter_sha256)"
            if not (adapter / "adapter_model.safetensors").is_file():
                _pull(hub, run_dir, out_root, [f"{adapter.relative_to(run_dir).as_posix()}/**"])
            targets.append(Target(
                id=f"{name}/{train_opsd.step_name(policy)}", kind="run", adapter=adapter, expected_sha256=expected,
                recorded_in=recorded_in, seed=seed, trunk=train_ppo.trunk_name(rc), run=name,
                branch=rc["phaseB"]["branch"], variant=train_ppo.variant(rc), step=policy, points=points,
                fork_step=K, n_b=n_b, carried_forward=carried, stopped_at=stopped_at,
                stop_reason=stop.get("reason") if stopped_at is not None else None))
    return targets, notes


def pi_k_target(cfg: Mapping, seed: int, runs: Sequence[Target], hub: train_critic.CriticHub | None) -> Target:
    """A seed's pi_K: the trunk's fork adapter. Its recorded sha256 is the fork_adapter_sha256 the seed's Phase B runs
    recorded (they must agree), else the adapter_id of the trunk's metrics row at rollout step K (the adapter that
    sampled pi_K's batch)."""
    pb = cfg["phaseB"]
    K = pb["fork_step"]
    c = {**cfg, "train": {**cfg["train"], "seed": seed}}
    trunk = train_ppo.trunk_name(c)
    trunk_root = resolve_path(pb["trunk_root"])
    trunk_dir = trunk_root / trunk
    fork = trunk_dir / train_opsd.fork_name(K) / "adapter"
    if not (fork / "adapter_model.safetensors").is_file():
        _pull(hub, trunk_dir, trunk_root, [f"{train_opsd.fork_name(K)}/adapter/**"])
    out_root = resolve_path(pb["out_root"])
    recorded = sorted({(stage_meta(out_root / name).get(train_ppo.STAGE) or {}).get("fork_adapter_sha256")
                       for name in {t.run for t in runs if t.seed == seed}} - {None})
    where = "the fork_adapter_sha256 of the seed's Phase B runs (run_meta)"
    if not recorded:
        if not (trunk_dir / train_opsd.METRICS).is_file():
            _pull(hub, trunk_dir, trunk_root, [train_opsd.METRICS])
        rows = [r for r in train_opsd.read_rows(trunk_dir / train_opsd.METRICS) if r.get("rollout_step") == K]
        recorded = [rows[-1]["adapter_id"]] if rows and rows[-1].get("adapter_id") else []
        where = f"{train_opsd._rel(trunk_dir / train_opsd.METRICS)} (rollout step {K}, adapter_id)"
    if len(recorded) > 1:
        raise FinalEvalError(f"pi_K of {trunk}: the seed's Phase B runs recorded {len(recorded)} different fork "
                             f"adapters {recorded}")
    return Target(id=f"pi_K/{trunk}", kind="pi_K", adapter=fork, expected_sha256=recorded[0] if recorded else None,
                  recorded_in=where, seed=seed, trunk=trunk, step=K, points={"K": K}, fork_step=K)


def targets_for(cfg: Mapping, seeds: Sequence[int], *, standard: bool,
                hub: train_critic.CriticHub | None) -> tuple[list[Target], list[str]]:
    """The targets in order (module docstring) and notes on the runs left out."""
    if standard:
        return [Target(id="base@standard", kind="base")], []
    targets, notes = [Target(id="base", kind="base")], []
    for seed in seeds:
        runs, skipped = run_targets(cfg, seed, hub)
        targets += [pi_k_target(cfg, seed, runs, hub), *runs]
        notes += skipped
    return targets, notes


def check_adapter(target: Target) -> str | None:
    """The sha256 of the target's adapter, refused (FinalEvalError) unless it is the one recorded for it."""
    if target.adapter is None:
        return None
    if not (target.adapter / "adapter_model.safetensors").is_file():
        raise FinalEvalError(f"{target.id}: {target.adapter} is missing (pass --hf_repo to pull it)")
    sha = rollout.adapter_sha256(target.adapter)
    if target.expected_sha256 is None:
        raise FinalEvalError(f"{target.id}: nothing records the sha256 of {target.adapter} ({target.recorded_in}): "
                             "refusing to evaluate an adapter that cannot be checked")
    if sha != target.expected_sha256:
        raise FinalEvalError(f"{target.id}: {target.adapter} has sha256 {sha}, but {target.recorded_in} recorded "
                             f"{target.expected_sha256}: not the adapter that run saved at that step")
    return sha


def eval_configs(cfg: Mapping, setting: Mapping) -> list[dict]:
    """The eval-anything configs of ``setting``'s sets (all of eval.config's with --standard)."""
    configs = evaluation.load_eval_configs(cfg)
    if setting["sets"] is None:
        return configs
    missing = sorted(set(setting["sets"]) - {c["name"] for c in configs})
    if missing:
        raise ConfigError(f"phaseB.final_eval.sets {missing} are not in {cfg['eval']['config']}")
    return [c for c in configs if c["name"] in setting["sets"]]


def evaluate(cfg: Mapping, targets: Sequence[Target], setting: Mapping, *, out_root: Path,
             hub: train_opsd.Hub) -> list[dict]:
    """Evaluate the targets not already in evals_final.jsonl, one vLLM engine and grading pool for all: a row per
    target, its per-problem results under <out_root>/<target id>/, a Hub push after each."""
    done = train_opsd.read_rows(out_root / EVALS_FINAL)
    todo = [t for t in targets if not any(same_eval(r, t.id, setting) for r in done)]
    for t in targets:
        if t not in todo:
            logger.info("%s: already evaluated with these settings, skipped", t.id)
    shas = {t.id: check_adapter(t) for t in todo}  # every refusal before the GPU starts
    if not todo:
        return []
    ecfg = copy.deepcopy(dict(cfg))
    ecfg["eval"]["samples_per_prompt"] = setting["samples_per_prompt"]
    configs = eval_configs(cfg, setting)
    rows = []
    with grading.GradingPool(cfg) as grader:
        llm = rollout.make_llm(cfg, enable_lora=True)
        for t in todo:
            started = time.perf_counter()
            out = evaluation.eval_checkpoint(ecfg, adapter_path=t.adapter, llm=llm, grader=grader,
                                             eval_configs=configs, output_dir=out_root / t.id, limit=None)
            results = out.get("results_path")
            row = {**t.record(), "adapter_sha256": shas[t.id], "settings": dict(setting),
                   "results_file": train_opsd._rel(results, out_root) if results else None,
                   "summary": out["summary"], "eval_wall_seconds": round(out["wall_seconds"], 1),
                   "wall_seconds": round(time.perf_counter() - started, 1),
                   "dataset_revisions": out.get("dataset_revisions"), "grading": out.get("grading"),
                   "finished_at": runmeta.now_iso()}
            data.append_jsonl(out_root / EVALS_FINAL, [row])
            rows.append(row)
            scores = {name: e.get("score") for name, e in out["summary"].items()}
            logger.info("%s: %s (%.0f s)", t.id, scores, row["wall_seconds"])
            hub.push(f"phaseB_final {t.id}", include_resume=True)
    return rows


def run(cfg: Mapping, *, seeds: Sequence[int], standard: bool = False, hf_repo: str | None = None,
        dry_run: bool = False, config_path: str = DEFAULT_CONFIG) -> dict:
    out_root = resolve_path(cfg["phaseB"]["final_eval"]["out_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    pull = train_critic.CriticHub(hf_repo)
    if hf_repo and not (out_root / EVALS_FINAL).is_file():  # rows of another machine: their targets are done
        _pull(pull, out_root, out_root, ["**"])
    setting = settings(cfg, standard)
    targets, notes = targets_for(cfg, seeds, standard=standard, hub=pull)
    for note in notes:
        logger.info("left out: %s", note)
    plan = {"targets": [t.record() for t in targets], "left_out": notes, "settings": setting}
    if dry_run:
        for t in targets:
            carried = (f"\tcarried forward: stopped at policy step {t.stopped_at} ({t.stop_reason}), stands for "
                       f"{t.points}" if t.carried_forward else "")
            print(f"{t.id}\t{train_opsd._rel(t.adapter) if t.adapter else '(no adapter)'}{carried}")
        for note in notes:
            print(f"left out\t{note}")
        return plan
    hub = train_opsd.Hub(hf_repo, out_root, HUB_PATH)
    hub.check()
    meta = runmeta.collect(cfg, stage=STAGE, config_path=config_path, with_platform=False)
    meta.update(status="running", phaseB_final={**plan, "seeds": list(seeds)})
    runmeta.write_stage_meta(out_root, meta)
    try:
        rows = evaluate(cfg, targets, setting, out_root=out_root, hub=hub)
    except BaseException as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:2000], finished_at=runmeta.now_iso())
        runmeta.write_stage_meta(out_root, meta)
        raise
    meta.update(status="done", finished_at=runmeta.now_iso(), evaluated=[r["target"] for r in rows],
                platform=chplatform.platform_info() if rows else None)
    runmeta.write_stage_meta(out_root, meta)
    hub.push_meta("phaseB_final done")
    return {**plan, "evaluated": [r["target"] for r in rows]}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="scripts/eval_final.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config (default {DEFAULT_CONFIG})")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="trunk seeds (default 0 1)")
    parser.add_argument("--standard", action="store_true",
                        help="the base model only, with the production eval (both sets, mean@4)")
    parser.add_argument("--hf_repo", default=None, help="private HF dataset repo: pull runs and adapters that are not "
                        "here, push the results to phaseB_final/")
    parser.add_argument("--dry_run", action="store_true", help="list the targets and stop (no GPU)")
    parser.add_argument("--allow_dirty", action="store_true",
                        help="start even if the git tree has uncommitted changes (run_meta records git diff --stat)")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        train_ppo.validate_config(cfg)
    except ConfigError as exc:
        parser.error(str(exc))
    if not args.dry_run:
        try:
            runmeta.require_clean_tree(args.allow_dirty)
        except runmeta.DirtyTreeError as exc:
            logger.error("%s", exc)
            return 2
    try:
        run(cfg, seeds=args.seeds, standard=args.standard, hf_repo=args.hf_repo, dry_run=args.dry_run,
            config_path=args.config)
    except (FinalEvalError, ConfigError) as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":  # vLLM may start its engine with spawn, which re-imports this file
    raise SystemExit(main())
