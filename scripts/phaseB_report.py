#!/usr/bin/env python
"""Phase B's pre-registered analysis (v1.4, v1.5), written before the data. Report only: it reads evals and writes.

  python scripts/phaseB_report.py [--seeds 0 1 2] [--config configs/phaseB.yaml] [--out DIR]

Inputs (local; pull them first, README): <final_eval.out_root>/evals_final.jsonl and its per-problem results (MATH-500
at mean@16, scripts/eval_final.py); else the runs' own mean@4 evals (<run>/evals.jsonl, eval/step_XXXX/) and the base
model's production eval (evals_final.jsonl's base@standard). The targets:
  base         the base model ("base"; at mean@4, "base@standard")
  pi_K         per seed, the trunk's fork policy ("pi_K/<trunk>"; at mean@4, b1's own eval at step K): the same scores
               at every point
  b1 .. b4, b2switch, b4switch    each run at K+20 (K + phaseB.eval_always) and K+N_B (its own N_B). An unstable run
               (stopped for a non-finite reason, train_ppo.NON_FINITE_REASONS) enters every comparison with its last
               policy carried forward to the points it did not reach, and every entry that used one is marked
A comparison pools every seed with its mean@16 final evals (v1.5.1): mean@16 over the seeds that have every one of its
targets at mean@16; a seed that has them only at mean@4 is left out and noted ("seed 2: mean@4 only, left out"). It
uses mean@4 (over the seeds that have them) only when no seed has them at mean@16, and records which ("metric"). The
same rule applies to each accuracy. Within a seed, a comparison's runs must stand for the same policy step at its point
(the same K+N_B): mixing N_B is a ValueError, never a silent comparison of step 100 with step 90.

On MATH-500, accuracies as fractions:
  accuracy    each target's mean@k accuracy, per seed and pooled (the per-problem mean over seeds, then over problems)
  contrasts   the mean over problems of a per-problem difference, with a paired percentile bootstrap over problems
              (--replicates 10000, --seed 0, 95%; problems in sorted id order), per seed and pooled (the per-problem
              difference averaged over the seeds), the SD of the per-seed estimates (seed_sd) and whether their signs
              agree (signs_agree):
                Q             b2 - pi_K
                H1            b2 - b4
                H2            b2 - b3
                H3            b2 - b1, b1 - pi_K
                H6            b2switch - b2ramp
                report-only   (b2 - b4)switch - (b2 - b4)ramp (H7), pi_K - base, b3/b4/b2switch/b4switch - pi_K,
                              b4switch - b4ramp, b2 - base
  H2 (EV)     EV(b2) - EV(b3) of the critics at K on the held-out prompts (each run's critic_heldout_K.parquet: the
              same pi_K targets): a paired bootstrap over prompts (in sorted id order), per seed and pooled (the mean
              over seeds of the per-seed difference, every seed resampled with the same prompts)
Claims (v1.5, phaseB.analysis), each part met (true), not met (false) or null (a target is missing); a hypothesis's
verdict needs every part at every point:
  superiority "A > B at P"           the pooled 95% CI's lower bound > 0, and (require_sign_agreement) every seed that
                                     has the targets has an estimate > 0
  non-inferiority "A >= B within m"  the pooled lower bound > -m, and (require_sign_agreement) every such seed's
                                     estimate > -m
  Q   b2 > pi_K at K+N_B
  H1  b2 > b4 at K+20 and at K+N_B
  H2  EV(b2) >= EV(b3) within ev_margin (the held-out prompts); b2 >= b3 within accuracy_margin at K+20 and at K+N_B
  H3  b2 > b1 at K+N_B; b1 is not above pi_K at K+N_B (the pooled CI of b1 - pi_K does not lie entirely above 0)
  H6  b2switch > b2ramp at K+20 and at K+N_B
Also every stop, per branch (run, step, reason: a non-finite stop is carried forward, any other is fixed and resumed),
and CRN at K: per seed, each run's and pilot's rollout_sha and prompt_ids_sha at rollout step K (scripts/crn_check.py's
step_hashes), identical or the groups that differ.
Writes <out>/report.json and <out>/report.md, the claims first (default <final_eval.out_root>/report/).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from critic_handoff import runmeta, stats, train_opsd, train_ppo
from critic_handoff.config import ConfigError, load_config, resolve_path
from critic_handoff.evaluation import per_problem

logger = logging.getLogger("phaseB_report")

EVAL = "math500"
METRICS = ("mean@16", "mean@4")  # in order of preference
BASE, PI_K = "base", "pi_K"
LAST = "K+N_B"
# run labels: (branch, kind)
RUNS = {"b1": ("b1", "ramp"), "b2": ("b2", "ramp"), "b3": ("b3", "ramp"), "b4": ("b4", "ramp"),
        "b2switch": ("b2", "switch"), "b4switch": ("b4", "switch")}
REPORT_ONLY = "report-only"
# contrast name -> (group, [(weight, label)]): the per-problem difference sum_j weight_j x score(label_j)
CONTRASTS = {
    "b2 - pi_K": ("Q", [(1, "b2"), (-1, PI_K)]),
    "b2 - b4": ("H1", [(1, "b2"), (-1, "b4")]),
    "b2 - b3": ("H2", [(1, "b2"), (-1, "b3")]),
    "b2 - b1": ("H3", [(1, "b2"), (-1, "b1")]),
    "b1 - pi_K": ("H3", [(1, "b1"), (-1, PI_K)]),
    "b2switch - b2ramp": ("H6", [(1, "b2switch"), (-1, "b2")]),
    "(b2 - b4)switch - (b2 - b4)ramp": (f"{REPORT_ONLY} (H7)", [(1, "b2switch"), (-1, "b4switch"), (-1, "b2"),
                                                               (1, "b4")]),
    "pi_K - base": (REPORT_ONLY, [(1, PI_K), (-1, BASE)]),
    "b3 - pi_K": (REPORT_ONLY, [(1, "b3"), (-1, PI_K)]),
    "b4 - pi_K": (REPORT_ONLY, [(1, "b4"), (-1, PI_K)]),
    "b2switch - pi_K": (REPORT_ONLY, [(1, "b2switch"), (-1, PI_K)]),
    "b4switch - pi_K": (REPORT_ONLY, [(1, "b4switch"), (-1, PI_K)]),
    "b4switch - b4ramp": (REPORT_ONLY, [(1, "b4switch"), (-1, "b4")]),
    "b2 - base": (REPORT_ONLY, [(1, "b2"), (-1, BASE)]),
}
H2_EV = "EV(b2) - EV(b3)"
# hypothesis -> its parts (rule, comparison, point): the pre-registered claims (v1.5); margins from phaseB.analysis
CLAIMS = {
    "Q": [("superiority", "b2 - pi_K", LAST)],
    "H1": [("superiority", "b2 - b4", "K+20"), ("superiority", "b2 - b4", LAST)],
    "H2": [("non_inferiority_ev", H2_EV, None), ("non_inferiority", "b2 - b3", "K+20"),
           ("non_inferiority", "b2 - b3", LAST)],
    "H3": [("superiority", "b2 - b1", LAST), ("not_above", "b1 - pi_K", LAST)],
    "H6": [("superiority", "b2switch - b2ramp", "K+20"), ("superiority", "b2switch - b2ramp", LAST)],
}


def points(cfg: Mapping) -> list[str]:
    """The analysis points: K + each of phaseB.eval_always (K+20), and K+N_B."""
    return [*(f"K+{a}" for a in cfg["phaseB"]["eval_always"]), LAST]


def _script(name: str):
    """Another script of scripts/ as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(f"_phaseB_report_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------------------------------------- inputs


def problem_scores(results_file: Path) -> dict[str, float]:
    """example_id -> the share of its samples graded correct (per-problem mean@k), from a quick_eval_*.json."""
    doc = json.loads(Path(results_file).read_text(encoding="utf-8"))
    examples = (doc.get("examples") or {}).get(EVAL)
    if examples is None:
        raise ValueError(f"{results_file} has no {EVAL} examples")
    return {pid: correct / n for pid, (correct, n) in per_problem(examples).items() if n}


def metric_of(row: Mapping) -> str:
    return f"mean@{row['settings']['samples_per_prompt']}"


def run_name(cfg: Mapping, label: str, seed: int) -> str:
    branch, kind = RUNS[label]
    return train_ppo.plan_name(cfg, branch, kind, seed)


def trunk_of(cfg: Mapping, seed: int) -> str:
    return train_ppo.trunk_name({**cfg, "train": {**cfg["train"], "seed": seed}})


def stage_meta(run_dir: Path) -> dict:
    return (runmeta.read_run_meta(run_dir).get("stages") or {}).get(train_ppo.STAGE) or {}


@dataclass
class Scored:
    """One target's per-problem scores, where they come from, and for a run which policy step stands for which."""

    scores: dict[str, float]
    source: str
    run: str | None = None
    step: int | None = None  # the policy step evaluated
    stands_for: int | None = None  # the point's step for this run (its own K + 20, K + N_B)
    carried_forward: bool = False  # an unstable run's stopped policy, standing for a later step


class Scores:
    """Per-problem MATH-500 scores of every target, by (label, seed, point, metric): evals_final.jsonl (mean@16, and
    base@standard at mean@4) and the runs' own evals.jsonl (mean@4)."""

    def __init__(self, cfg: Mapping, seeds: Sequence[int]):
        self.cfg, self.seeds = cfg, list(seeds)
        self.final_root = resolve_path(cfg["phaseB"]["final_eval"]["out_root"])
        self.out_root = resolve_path(cfg["phaseB"]["out_root"])
        self.final = train_opsd.read_rows(self.final_root / "evals_final.jsonl")
        self.cache: dict = {}

    def _final_rows(self, metric: str, **match) -> list[dict]:
        return [r for r in self.final if r.get("results_file") and metric_of(r) == metric
                and EVAL in ((r.get("settings") or {}).get("sets") or [EVAL])
                and all(r.get(k) == v for k, v in match.items())]

    def _scored(self, path: Path, **fields) -> Scored:
        return Scored(problem_scores(path), train_opsd._rel(path), **fields)

    def run_plan(self, name: str) -> dict[str, tuple[int, int]] | None:
        """{point: (the step it stands for, the policy step evaluated)} of a done or unstable run, from its run_meta
        (an unstable run's policy at a point it did not reach: the one its stop saved); None otherwise."""
        stage = stage_meta(self.out_root / name)
        pb, stop = stage.get(train_ppo.STAGE) or {}, stage.get("early_stop") or {}
        if not stage or pb.get("pilot"):
            return None
        if stage.get("status") == "done":
            stopped_at = None
        elif stage.get("status") == "stopped" and stop.get("reason") in train_ppo.NON_FINITE_REASONS:
            stopped_at = int(stop["state_step"])
        else:
            return None
        K, n_b = int(pb["fork_step"]), int(pb["steps"])
        out = {f"K+{a}": K + a for a in self.cfg["phaseB"]["eval_always"] if a <= n_b}
        out[LAST] = K + n_b
        return {p: (s, s if stopped_at is None or stopped_at >= s else stopped_at) for p, s in out.items()}

    def own_eval(self, name: str, step: int, metric: str) -> Path | None:
        """A run's own eval of policy step ``step`` at ``metric`` (its evals.jsonl): the results file."""
        run_dir = self.out_root / name
        rows = [r for r in train_opsd.read_rows(run_dir / train_opsd.EVALS) if r.get("step") == step
                and r.get("results_file") and (r.get("evals") or {}).get(EVAL, {}).get("metric") == metric]
        return run_dir / rows[-1]["results_file"] if rows else None

    def get(self, label: str, seed: int | None, point: str | None, metric: str) -> Scored | None:
        key = (label, seed, point, metric)
        if key not in self.cache:
            self.cache[key] = self._load(label, seed, point, metric)
        return self.cache[key]

    def _load(self, label: str, seed: int | None, point: str | None, metric: str) -> Scored | None:
        if label == BASE:
            rows = self._final_rows(metric, target="base" if metric == METRICS[0] else "base@standard")
            return self._scored(self.final_root / rows[-1]["results_file"]) if rows else None
        if label == PI_K:  # the same at every point
            if metric == METRICS[0]:
                rows = self._final_rows(metric, target=f"pi_K/{trunk_of(self.cfg, seed)}")
                return self._scored(self.final_root / rows[-1]["results_file"]) if rows else None
            b1 = run_name(self.cfg, "b1", seed)
            K = (stage_meta(self.out_root / b1).get(train_ppo.STAGE) or {}).get("fork_step",
                                                                               self.cfg["phaseB"]["fork_step"])
            path = self.own_eval(b1, int(K), metric)
            return self._scored(path) if path else None
        name = run_name(self.cfg, label, seed)
        if metric == METRICS[0]:
            rows = [r for r in self._final_rows(metric, run=name) if point in (r.get("points") or {})]
            if not rows:
                return None
            r = rows[-1]
            stands_for = int(r["points"][point])
            return self._scored(self.final_root / r["results_file"], run=name, step=int(r["step"]),
                                stands_for=stands_for, carried_forward=int(r["step"]) < stands_for)
        plan = self.run_plan(name) or {}
        if point not in plan:
            return None
        stands_for, policy = plan[point]
        path = self.own_eval(name, policy, metric)
        return self._scored(path, run=name, step=policy, stands_for=stands_for,
                            carried_forward=policy < stands_for) if path else None


# --------------------------------------------------------------------------------------------- statistics


def _aligned(maps: Sequence[Mapping[str, float]], what: str) -> tuple[list[str], np.ndarray]:
    """The problems of every map (they must be the same ones) and their scores, (len(maps), problems)."""
    ids = sorted(maps[0])
    for m in maps[1:]:
        if set(m) != set(ids):
            raise ValueError(f"{what}: the evals cover different problems ({len(set(m) ^ set(ids))} differ)")
    return ids, np.array([[m[i] for i in ids] for m in maps], dtype=np.float64)


def pick(seeds: Sequence[int], load: Callable[[int, str], object | None]) -> tuple[str | None, dict, str | None]:
    """The metric of one comparison and the seeds it pools (v1.5.1; ``load(seed, metric)`` is None when a target is
    missing): mean@16 over the seeds that have every target at mean@16, a seed that has them only at mean@4 left out
    and noted ("seed 2: mean@4 only, left out"); mean@4 over the seeds that have them only when no seed has them at
    mean@16. Mixing would widen every pooled CI: at mean@4, sampling noise alone makes it about 1.6x as wide over three
    seeds as at mean@16 over two. Returns (metric, {seed: loaded}, note)."""
    at16 = {s: v for s in seeds if (v := load(s, METRICS[0])) is not None}
    at4 = {s: v for s in seeds if (v := load(s, METRICS[1])) is not None}
    if at16:
        left = sorted(s for s in at4 if s not in at16)
        return METRICS[0], at16, "; ".join(f"seed {s}: {METRICS[1]} only, left out" for s in left) or None
    if at4:
        return METRICS[1], at4, None
    return None, {}, "no seed has every target at mean@16 or at mean@4"


def seed_spread(estimates: Sequence[float]) -> dict:
    """seed_sd (the sample SD of the per-seed estimates; null with one seed) and signs_agree (every estimate > 0, or
    every one < 0; null with one seed)."""
    if len(estimates) < 2:
        return {"seed_sd": None, "signs_agree": None}
    return {"seed_sd": float(np.std(estimates, ddof=1)),
            "signs_agree": all(e > 0 for e in estimates) or all(e < 0 for e in estimates)}


def check_same_step(terms: Sequence[tuple[int, str]], got: Sequence[Scored], seed: int, point: str) -> None:
    """Within a seed, a comparison's runs must stand for the same policy step at the point (base and pi_K aside)."""
    runs = [(g.run, g.stands_for) for (_, label), g in zip(terms, got) if label in RUNS]
    if len({step for _, step in runs}) > 1:
        raise ValueError(f"seed {seed}, {point}: the runs of a comparison stand for different policy steps: "
                         f"{', '.join(f'{run} at step {step}' for run, step in runs)}. Every run of a seed must have "
                         "the same N_B (phaseB.steps): step 100 is never compared with step 90")


def contrast(terms: Sequence[tuple[int, str]], scores: Scores, seeds: Sequence[int], point: str,
             replicates: int, seed: int) -> dict:
    """One contrast at one point (module docstring): per seed and pooled, with the metric pick chose, the spread over
    seeds, and the carried-forward targets it used."""

    def load(s: int, metric: str):
        got = [scores.get(label, s, point, metric) for _, label in terms]
        return got if all(g is not None for g in got) else None

    metric, found, note = pick(seeds, load)
    out: dict = {"metric": metric, "per_seed": {}, "pooled": None, "seed_sd": None, "signs_agree": None,
                 "carried_forward": [], **({"note": note} if note else {})}
    if not found:
        return out
    weights = np.array([w for w, _ in terms], dtype=np.float64)

    def summary(d: np.ndarray) -> dict:
        ci = stats.bootstrap_ci(stats.mean_rows, (d,), replicates, seed)
        return {"estimate": float(d.mean()), "ci": [ci["low"], ci["high"]], "n_problems": int(d.size)}

    diffs, problem_sets = [], []
    for s, got in found.items():
        check_same_step(terms, got, s, point)
        ids, x = _aligned([g.scores for g in got], f"seed {s} {point}")
        d = weights @ x
        here = [carried(s, g) for g in got if g.carried_forward]
        out["per_seed"][str(s)] = {**summary(d), **({"carried_forward": here} if here else {})}
        out["carried_forward"] += here
        diffs.append(d)
        problem_sets.append(dict.fromkeys(ids, 0.0))
    _aligned(problem_sets, f"{point}, across seeds")
    out["pooled"] = {**summary(np.mean(diffs, axis=0)), "seeds": sorted(found)}
    out.update(seed_spread([e["estimate"] for e in out["per_seed"].values()]))
    return out


def carried(seed: int, g: Scored) -> dict:
    """A carried-forward target: the step it stands for (its run's own K+20 or K+N_B) and the step of the policy
    actually evaluated, where the run stopped (eval_final's stopped_at)."""
    return {"seed": seed, "run": g.run, "stands_for": g.stands_for, "stopped_at": g.step}


def carried_text(c: Mapping) -> str:
    return (f"seed {c['seed']}, {c['run']}: stands for step {c['stands_for']}; the policy evaluated is the stopped "
            f"one, step {c['stopped_at']}")


def accuracy(scores: Scores, label: str, seeds: Sequence[int], point: str | None) -> dict:
    """A target's MATH-500 accuracy per seed and pooled (the per-problem mean over seeds, then over problems)."""
    metric, found, note = pick(seeds, lambda s, m: scores.get(label, s, point, m))
    if not found:
        return {"metric": None, "per_seed": {}, "pooled": None, "seeds": []}
    ids, x = _aligned([g.scores for g in found.values()], f"{label} {point}")
    here = [carried(s, g) for s, g in found.items() if g.carried_forward]
    return {"metric": metric, "per_seed": {str(s): float(np.mean(list(g.scores.values()))) for s, g in found.items()},
            "pooled": float(x.mean(axis=0).mean()), "seeds": sorted(found), "n_problems": len(ids),
            **({"carried_forward": here} if here else {}), **({"note": note} if note else {})}


def base_accuracy(scores: Scores) -> dict:
    """The base model's MATH-500 accuracy (mean@16, else the production eval's mean@4)."""
    for metric in METRICS:
        found = scores.get(BASE, None, None, metric)
        if found is not None:
            return {"metric": metric, "accuracy": float(np.mean(list(found.scores.values()))),
                    "n_problems": len(found.scores)}
    return {"metric": None, "accuracy": None, "n_problems": 0}


def ev_difference_rows(*arrays: np.ndarray) -> np.ndarray:
    """Bootstrap statistic: the mean over seeds of EV(p_hat_K, V_b2) - EV(p_hat_K, V_b3), arrays (p, a, b) per seed."""
    triples = [arrays[i : i + 3] for i in range(0, len(arrays), 3)]
    return np.mean([stats.explained_variance_rows(p, a) - stats.explained_variance_rows(p, b)
                    for p, a, b in triples], axis=0)


def read_heldout(path: Path) -> dict[str, tuple[float, float]]:
    import pyarrow.parquet as pq

    return {r["prompt_id"]: (float(r["p_hat_k"]), float(r["v0"]))
            for r in pq.read_table(path, columns=["prompt_id", "p_hat_k", "v0"]).to_pylist()}


def h2(cfg: Mapping, seeds: Sequence[int], replicates: int, seed: int) -> dict:
    """EV(b2) - EV(b3) at K on the held-out prompts (module docstring)."""
    out_root = resolve_path(cfg["phaseB"]["out_root"])
    per_seed, arrays, ids0 = {}, [], None
    for s in seeds:
        paths = {label: out_root / run_name(cfg, label, s) / f"{train_ppo.HELDOUT_K}.parquet" for label in ("b2", "b3")}
        if not all(p.is_file() for p in paths.values()):
            continue
        b2, b3 = read_heldout(paths["b2"]), read_heldout(paths["b3"])
        if set(b2) != set(b3):
            raise ValueError(f"seed {s}: b2's and b3's held-out files cover different prompts")
        ids = sorted(b2)
        if any(b2[i][0] != b3[i][0] for i in ids):
            raise ValueError(f"seed {s}: b2's and b3's p_hat_K differ: not the same held-out targets")
        p, a, b = (np.array([b2[i][0] for i in ids]), np.array([b2[i][1] for i in ids]),
                   np.array([b3[i][1] for i in ids]))
        ci = stats.bootstrap_ci(ev_difference_rows, (p, a, b), replicates, seed)
        ev_a, ev_b = stats.explained_variance(p, a), stats.explained_variance(p, b)
        difference = ev_a - ev_b if ev_a is not None and ev_b is not None else None
        per_seed[str(s)] = {"ev_b2": ev_a, "ev_b3": ev_b, "difference": difference, "estimate": difference,
                            "ci": [ci["low"], ci["high"]], "n_prompts": len(ids),
                            "files": {k: train_opsd._rel(v) for k, v in paths.items()}}
        if ids0 is None:
            ids0 = ids
        elif ids != ids0:
            raise ValueError(f"seed {s}: other held-out prompts than the other seeds'")
        arrays += [p, a, b]
    out = {"per_seed": per_seed, "pooled": None, "seed_sd": None, "signs_agree": None}
    if arrays:
        ci = stats.bootstrap_ci(ev_difference_rows, arrays, replicates, seed)
        diffs = [v["difference"] for v in per_seed.values()]
        pooled = float(np.mean(diffs)) if None not in diffs else None
        out["pooled"] = {"difference": pooled, "estimate": pooled, "ci": [ci["low"], ci["high"]],
                         "seeds": [int(s) for s in per_seed]}
        out.update(seed_spread([d for d in diffs if d is not None]))
    return out


# -------------------------------------------------------------------------------------------------- claims


def met_superiority(low: float, estimates: Sequence[float], require_signs: bool) -> bool:
    """"A > B": the pooled 95% CI's lower bound > 0, and every seed's estimate > 0 (with require_signs)."""
    return low > 0 and (not require_signs or all(e > 0 for e in estimates))


def met_non_inferiority(low: float, estimates: Sequence[float], margin: float, require_signs: bool) -> bool:
    """"A >= B within m": the pooled lower bound > -m, and every seed's estimate > -m (with require_signs)."""
    return low > -margin and (not require_signs or all(e > -margin for e in estimates))


def met_not_above(low: float) -> bool:
    """"A not above B": the pooled CI does not lie entirely above 0."""
    return not low > 0


def verdict(mets: Sequence[bool | None]) -> bool | None:
    """A hypothesis needs every part: false if one is not met, null if one is null (a missing target), else true."""
    if any(m is False for m in mets):
        return False
    return None if any(m is None for m in mets) else True


def claims(report: Mapping, analysis: Mapping) -> dict:
    """The pre-registered claims (CLAIMS, module docstring), each part with its rule, the numbers it used and met."""
    signs, out = bool(analysis["require_sign_agreement"]), {}
    sign_text = ", and every seed's estimate {} {}".format
    for hypothesis, parts in CLAIMS.items():
        entries = []
        for rule, comparison, point in parts:
            entry = report["h2"] if rule == "non_inferiority_ev" else (report["contrasts"][comparison] or {}).get(point)
            margin = {"non_inferiority_ev": analysis["ev_margin"],
                      "non_inferiority": analysis["accuracy_margin"]}.get(rule)
            where = "on the held-out prompts" if point is None else f"at {point}"
            if rule == "superiority":
                text = f"{comparison} > 0 {where}: the pooled 95% CI's lower bound > 0" + (
                    sign_text(">", 0) if signs else "")
            elif rule == "not_above":
                text = f"{comparison} not above 0 {where}: the pooled 95% CI does not lie entirely above 0"
            else:
                text = f"{comparison} > -{margin:g} {where}: the pooled 95% CI's lower bound > -{margin:g}" + (
                    sign_text(">", f"-{margin:g}") if signs else "")
            pooled = (entry or {}).get("pooled") or {}
            low = (pooled.get("ci") or [None])[0]
            estimates = [e["estimate"] for e in ((entry or {}).get("per_seed") or {}).values()]
            met = None
            if low is not None and None not in estimates:
                met = (met_superiority(low, estimates, signs) if rule == "superiority" else met_not_above(low)
                       if rule == "not_above" else met_non_inferiority(low, estimates, margin, signs))
            entries.append({"rule": rule.replace("_ev", ""), "comparison": comparison, "point": point,
                            "margin": margin, "text": text, "metric": (entry or {}).get("metric", "EV"),
                            "pooled_estimate": pooled.get("estimate"), "pooled_ci": pooled.get("ci"),
                            "per_seed": {s: e["estimate"] for s, e in ((entry or {}).get("per_seed") or {}).items()},
                            "seeds": pooled.get("seeds"),
                            **({"note": entry["note"]} if (entry or {}).get("note") else {}),
                            "carried_forward": (entry or {}).get("carried_forward") or [], "met": met})
        out[hypothesis] = {"parts": entries, "verdict": verdict([e["met"] for e in entries])}
    return out


# --------------------------------------------------------------------------------------------- stops, CRN


def stops(cfg: Mapping, seeds: Sequence[int], final: Sequence[Mapping]) -> dict[str, list]:
    """Every stopped run, per branch label: run, seed, the policy step it stopped at, the reason, and whether it is
    carried forward (a non-finite stop) or to be fixed and resumed. From the runs' run_meta, and from evals_final.jsonl
    for an unstable run whose folder is not here."""
    out_root = resolve_path(cfg["phaseB"]["out_root"])
    out: dict[str, list] = {}
    for label in RUNS:
        for s in seeds:
            name = run_name(cfg, label, s)
            stage = stage_meta(out_root / name)
            stop = stage.get("early_stop") or {}
            if stage.get("status") == "stopped":
                entry = {"run": name, "seed": s, "step": stop.get("step"), "state_step": stop.get("state_step"),
                         "reason": stop.get("reason")}
            else:
                rows = [r for r in final if r.get("run") == name and r.get("stopped_at") is not None]
                if stage or not rows:
                    continue
                entry = {"run": name, "seed": s, "step": rows[-1]["stopped_at"] + 1,
                         "state_step": rows[-1]["stopped_at"], "reason": rows[-1].get("stop_reason")}
            terminal = entry["reason"] in train_ppo.NON_FINITE_REASONS
            entry.update(carried_forward=terminal, action="carried forward" if terminal else "fix and resume")
            out.setdefault(label, []).append(entry)
    return out


def crn_at_k(cfg: Mapping, seeds: Sequence[int]) -> dict:
    """Per seed, each run's and pilot's (under phaseB.pilot_root) rollout_sha and prompt_ids_sha at rollout step K
    (scripts/crn_check.py's step_hashes: the metrics rows', else the rollout parquet's), and whether they are
    identical or which groups differ."""
    step_hashes = _script("crn_check").step_hashes
    K = cfg["phaseB"]["fork_step"]
    out_root, pilot_root = resolve_path(cfg["phaseB"]["out_root"]), resolve_path(cfg["phaseB"]["pilot_root"])
    out = {}
    for s in seeds:
        trunk = trunk_of(cfg, s)
        dirs = [(name, out_root / name) for name in (run_name(cfg, label, s) for label in RUNS)]
        if pilot_root.is_dir():
            for d in sorted(p for p in pilot_root.iterdir() if p.is_dir()):
                pb = stage_meta(d).get(train_ppo.STAGE) or {}
                if pb.get("seed") == s and pb.get("trunk") == trunk:
                    dirs.append((f"pilot:{d.name}", d))
        entries = []
        for name, d in dirs:
            if not (d / train_opsd.METRICS).is_file():
                continue
            h = step_hashes(d).get(K)
            entries.append({"run": name, **({"prompt_ids_sha": h["prompt_ids_sha"], "rollout_sha": h["rollout_sha"]}
                                            if h else {"missing": f"no rollout step {K}"})})
        groups: dict = {}
        for e in entries:
            if "missing" not in e:
                groups.setdefault((e["prompt_ids_sha"], e["rollout_sha"]), []).append(e["run"])
        out[str(s)] = {"rollout_step": K, "runs": entries,
                       "identical": len(groups) == 1 if groups else None,
                       "groups": [{"prompt_ids_sha": k[0], "rollout_sha": k[1], "runs": v} for k, v in groups.items()]}
    return out


def build_report(cfg: Mapping, seeds: Sequence[int], *, replicates: int = 10000, seed: int = 0) -> dict:
    scores = Scores(cfg, seeds)
    pts = points(cfg)
    report: dict = {"seeds": list(seeds), "points": pts, "replicates": replicates, "seed": seed,
                    "percentiles": [2.5, 97.5], "eval": EVAL, "analysis": dict(cfg["phaseB"]["analysis"]),
                    "base": base_accuracy(scores), "accuracy": {PI_K: accuracy(scores, PI_K, seeds, None)},
                    "contrasts": {}}
    for label in RUNS:
        report["accuracy"][label] = {point: accuracy(scores, label, seeds, point) for point in pts}
    for name, (group, terms) in CONTRASTS.items():
        report["contrasts"][name] = {"group": group, **{point: contrast(terms, scores, seeds, point, replicates, seed)
                                                        for point in pts}}
    report["h2"] = h2(cfg, seeds, replicates, seed)
    report["claims"] = claims(report, cfg["phaseB"]["analysis"])
    report["stops"] = stops(cfg, seeds, scores.final)
    report["crn_at_k"] = crn_at_k(cfg, seeds)
    report["sources"] = {f"{k[0]} seed {k[1]} {k[2]} ({k[3]})": v.source for k, v in sorted(
        scores.cache.items(), key=lambda kv: str(kv[0])) if v is not None}
    return report


# ------------------------------------------------------------------------------------------------- output


def _cell(x, spec: str = "+.3f") -> str:
    return "n/a" if x is None else format(x, spec)


def _ci(entry: Mapping | None, spec: str = "+.3f") -> str:
    if not entry:
        return "n/a"
    low, high = entry["ci"]
    return f"{_cell(entry.get('estimate'), spec)} [{_cell(low, spec)}, {_cell(high, spec)}]"


def _met(x: bool | None) -> str:
    return {True: "met", False: "not met", None: "n/a"}[x]


def markdown(report: Mapping) -> str:
    seeds = [str(s) for s in report["seeds"]]
    claim_notes: list[str] = []
    accuracy_notes: list[str] = []
    lines = ["# Phase B report (pre-registered analysis, v1.4 to v1.5.1)", "",
             f"MATH-500 accuracies as fractions; paired percentile bootstrap over problems ({report['replicates']} "
             f"replicates, seed {report['seed']}, 95%). A comparison pools every seed with its mean@16 final evals (a "
             "seed with its targets at mean@4 only is left out, as the notes say); mean@4 only when no seed has them "
             "at mean@16. * marks an entry that used a carried-forward policy (an "
             "unstable run's stopped policy): the notes under each table give the step it stands for and the step it "
             "was evaluated at.", "", "## Claims", "",
             "| claim | part | metric | pooled [95% CI] | per seed | met |", "|---|---|---|---|---|---|"]
    for hypothesis, c in report["claims"].items():
        for part in c["parts"]:
            per_seed = ", ".join(f"{s}: {_cell(v)}" for s, v in part["per_seed"].items()) or "n/a"
            pooled = (f"{_cell(part['pooled_estimate'])} [{_cell(part['pooled_ci'][0])}, "
                      f"{_cell(part['pooled_ci'][1])}]" if part["pooled_ci"] else "n/a")
            star = "*" if part["carried_forward"] else ""
            lines.append(f"| {hypothesis} | {part['text']}{star} | {part['metric'] or 'n/a'} | {pooled} | {per_seed} "
                         f"| {_met(part['met'])} |")
            claim_notes += [f"- {hypothesis}, {part['comparison']} at {part['point']}: carried forward: "
                            f"{carried_text(c)}" for c in part["carried_forward"]]
            if part.get("note"):
                claim_notes.append(f"- {hypothesis}, {part['comparison']} at {part['point']}: {part['note']}")
    lines += ["", *claim_notes] if claim_notes else []
    lines += ["", "Verdicts (every part at every point): "
              + "; ".join(f"{h}: {_met(c['verdict'])}" for h, c in report["claims"].items()), "",
              "## Accuracy", "", "| target | point | metric | " + " | ".join(f"seed {s}" for s in seeds)
              + " | pooled |", "|---|---|---|" + "---|" * len(seeds) + "---|"]
    base, pi_k = report["base"], report["accuracy"][PI_K]
    lines.append(f"| base | every | {base['metric'] or 'n/a'} | " + " | ".join("" for _ in seeds)
                 + f" | {_cell(base['accuracy'], '.3f')} |")
    lines.append(f"| pi_K | every | {pi_k['metric'] or 'n/a'} | "
                 + " | ".join(_cell(pi_k["per_seed"].get(s), ".3f") for s in seeds)
                 + f" | {_cell(pi_k['pooled'], '.3f')} |")
    for label in RUNS:
        for point in report["points"]:
            a = report["accuracy"][label][point]
            star = "*" if a.get("carried_forward") else ""
            lines.append(f"| {label}{star} | {point} | {a['metric'] or 'n/a'} | "
                         + " | ".join(_cell(a["per_seed"].get(s), ".3f") for s in seeds)
                         + f" | {_cell(a['pooled'], '.3f')} |")
            accuracy_notes += [f"- {label} at {point}: carried forward: {carried_text(c)}"
                               for c in a.get("carried_forward", [])]
            if a.get("note"):
                accuracy_notes.append(f"- {label} at {point}: {a['note']}")
    lines += ["", *accuracy_notes] if accuracy_notes else []
    lines += ["", "## Paired contrasts", "",
              "| group | contrast | point | metric | " + " | ".join(f"seed {s}" for s in seeds)
              + " | pooled | seed SD | signs agree |", "|---|---|---|---|" + "---|" * len(seeds) + "---|---|---|"]
    notes = []
    for name, c in report["contrasts"].items():
        for point in report["points"]:
            e = c[point]
            star = "*" if e["carried_forward"] else ""
            agree = {True: "yes", False: "no", None: "n/a"}[e["signs_agree"]]
            lines.append(f"| {c['group']} | {name}{star} | {point} | {e['metric'] or 'n/a'} | "
                         + " | ".join(_ci(e["per_seed"].get(s)) for s in seeds)
                         + f" | {_ci(e['pooled'])} | {_cell(e['seed_sd'], '.3f')} | {agree} |")
            if e.get("note"):
                notes.append(f"- {name} at {point}: {e['note']}")
            notes += [f"- {name} at {point}: carried forward: {carried_text(c)}" for c in e["carried_forward"]]
    lines += ["", *notes] if notes else []
    h = report["h2"]
    lines += ["", "## H2: EV(b2) - EV(b3) of the critics at K, held-out prompts", "",
              "| seed | EV b2 | EV b3 | difference [95% CI] | prompts |", "|---|---|---|---|---|"]
    for s, e in h["per_seed"].items():
        lines.append(f"| {s} | {_cell(e['ev_b2'], '.3f')} | {_cell(e['ev_b3'], '.3f')} | {_ci(e)} | "
                     f"{e['n_prompts']} |")
    if h["pooled"]:
        lines.append(f"| pooled ({', '.join(map(str, h['pooled']['seeds']))}) | | | {_ci(h['pooled'])} | |")
    lines += ["", "## Stops", ""]
    listed = [(label, e) for label, entries in report["stops"].items() for e in entries]
    lines += [f"- {label}: {e['run']} stopped at policy step {e['step']} for {e['reason']}: {e['action']}"
              for label, e in listed] or ["None."]
    lines += ["", "## CRN at K (rollout step K: the same prompts and rollouts in every run of a seed)", ""]
    for s, c in report["crn_at_k"].items():
        if c["identical"] is None:
            lines.append(f"- seed {s}: no run here")
        elif c["identical"]:
            lines.append(f"- seed {s}: identical ({', '.join(c['groups'][0]['runs'])})")
        else:
            groups = "; ".join(f"{g['runs']} (prompts {g['prompt_ids_sha']}, rollouts {g['rollout_sha']})"
                               for g in c["groups"])
            lines.append(f"- seed {s}: DIFFER: {groups}")
        lines += [f"  - {e['run']}: {e['missing']}" for e in c["runs"] if "missing" in e]
    return "\n".join(lines) + "\n"


def write_report(report: Mapping, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = runmeta.atomic_write_json(out_dir / "report.json", report)
    md_path = out_dir / "report.md"
    md_path.write_text(markdown(report), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="scripts/phaseB_report.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/phaseB.yaml", help="config (default configs/phaseB.yaml)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="trunk seeds (default 0 1 2)")
    parser.add_argument("--replicates", type=int, default=10000, help="bootstrap replicates (default 10000)")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
    parser.add_argument("--out", default=None, help="output dir (default <final_eval.out_root>/report)")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        train_ppo.validate_config(cfg)
    except ConfigError as exc:
        parser.error(str(exc))
    try:
        report = build_report(cfg, args.seeds, replicates=args.replicates, seed=args.seed)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    report.update(created_at=runmeta.now_iso(), config=args.config)
    out = resolve_path(args.out) if args.out else resolve_path(cfg["phaseB"]["final_eval"]["out_root"]) / "report"
    json_path, md_path = write_report(report, out)
    print(md_path.read_text(encoding="utf-8"))
    logger.info("wrote %s and %s", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
