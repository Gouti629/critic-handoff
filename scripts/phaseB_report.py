#!/usr/bin/env python
"""Phase B's pre-registered analysis (v1.4), written before the data. Report only: it reads evals and writes a report.

  python scripts/phaseB_report.py [--seeds 0 1 2] [--config configs/phaseB.yaml] [--out DIR]

Inputs (local; pull them first, README): <final_eval.out_root>/evals_final.jsonl and its per-problem results (MATH-500
at mean@16, scripts/eval_final.py); else each run's own mean@4 evals (<run>/evals.jsonl, eval/step_XXXX/) and the
base model's production eval (evals_final.jsonl's base@standard). Every seed that has a comparison's targets is pooled
(the seeds that complete): the comparison uses mean@16 when all of them have every target at mean@16, else mean@4 when
all of them have that, and records which ("metric"); a seed left out is noted.

At K+20 (K + phaseB.eval_always) and K+N_B (each run's own N_B), on MATH-500:
  accuracy    each run's mean@k accuracy, per seed and pooled (the per-problem mean over seeds, then over problems)
  contrasts   the mean over problems of a per-problem difference, with a paired percentile bootstrap over problems
              (--replicates 10000, --seed 0, 95%; problems in sorted id order), per seed and pooled (the
              per-problem difference averaged over the seeds that have every target):
                H1-H3 (primary, ramp)   b2 - b4, b2 - b3, b2 - b1, b2 - base
                H6                      b2switch - b2ramp, b4switch - b4ramp
                H7 (report-only)        (b2 - b4)switch - (b2 - b4)ramp
  H2          EV(b2) - EV(b3) of the critics at K on the held-out prompts (each run's critic_heldout_K.parquet: the
              same pi_K targets): a paired bootstrap over prompts (in sorted id order), per seed and pooled (the mean
              over seeds of the per-seed difference, every seed resampled with the same prompts)
Writes <out>/report.json and <out>/report.md (default <final_eval.out_root>/report/).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from critic_handoff import runmeta, stats, train_opsd, train_ppo
from critic_handoff.config import ConfigError, load_config, resolve_path
from critic_handoff.evaluation import per_problem

logger = logging.getLogger("phaseB_report")

EVAL = "math500"
METRICS = ("mean@16", "mean@4")  # in order of preference
BASE = "base"
# run labels: (branch, kind); "base" is the base model
RUNS = {"b1": ("b1", "ramp"), "b2": ("b2", "ramp"), "b3": ("b3", "ramp"), "b4": ("b4", "ramp"),
        "b2switch": ("b2", "switch"), "b4switch": ("b4", "switch")}
# contrast name -> (group, [(weight, label)]): the per-problem difference sum_j weight_j x score(label_j)
CONTRASTS = {
    "b2 - b4": ("H1-H3 (primary, ramp)", [(1, "b2"), (-1, "b4")]),
    "b2 - b3": ("H1-H3 (primary, ramp)", [(1, "b2"), (-1, "b3")]),
    "b2 - b1": ("H1-H3 (primary, ramp)", [(1, "b2"), (-1, "b1")]),
    "b2 - base": ("H1-H3 (primary, ramp)", [(1, "b2"), (-1, BASE)]),
    "b2switch - b2ramp": ("H6", [(1, "b2switch"), (-1, "b2")]),
    "b4switch - b4ramp": ("H6", [(1, "b4switch"), (-1, "b4")]),
    "(b2 - b4)switch - (b2 - b4)ramp": ("H7 (report-only)", [(1, "b2switch"), (-1, "b4switch"), (-1, "b2"),
                                                             (1, "b4")]),
}
LAST = "K+N_B"


def points(cfg: Mapping) -> list[str]:
    """The analysis points: K + each of phaseB.eval_always (K+20), and K+N_B."""
    return [*(f"K+{a}" for a in cfg["phaseB"]["eval_always"]), LAST]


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


class Scores:
    """Per-problem MATH-500 scores of every target, by (label, seed, point, metric): evals_final.jsonl (mean@16, and
    base@standard at mean@4) and the runs' own evals.jsonl (mean@4)."""

    def __init__(self, cfg: Mapping, seeds: Sequence[int]):
        self.cfg, self.seeds = cfg, list(seeds)
        self.final_root = resolve_path(cfg["phaseB"]["final_eval"]["out_root"])
        self.out_root = resolve_path(cfg["phaseB"]["out_root"])
        self.final = train_opsd.read_rows(self.final_root / "evals_final.jsonl")
        self.cache: dict = {}
        self.sources: dict = {}

    def _final(self, target_id: str, metric: str) -> dict | None:
        rows = [r for r in self.final if r.get("target") == target_id and metric_of(r) == metric
                and EVAL in ((r.get("settings") or {}).get("sets") or [EVAL]) and r.get("results_file")]
        if not rows:
            return None
        path = self.final_root / rows[-1]["results_file"]
        self.sources[(target_id, metric)] = train_opsd._rel(path)
        return problem_scores(path)

    def _own(self, name: str, step: int, metric: str) -> dict | None:
        run_dir = self.out_root / name
        rows = [r for r in train_opsd.read_rows(run_dir / train_opsd.EVALS) if r.get("step") == step
                and r.get("results_file") and (r.get("evals") or {}).get(EVAL, {}).get("metric") == metric]
        if not rows:
            return None
        path = run_dir / rows[-1]["results_file"]
        self.sources[(f"{name}/{train_opsd.step_name(step)}", metric)] = train_opsd._rel(path)
        return problem_scores(path)

    def steps(self, label: str, seed: int) -> dict[str, int] | None:
        """{point: policy step} of a done run (K + each of eval_always up to N_B, K+N_B), its K and N_B from what
        eval_final recorded, else from the run's run_meta; None for a run that is not here or not done."""
        name = run_name(self.cfg, label, seed)
        rows = [r for r in self.final if r.get("run") == name and r.get("fork_step") is not None]
        if rows:
            K, n_b = int(rows[-1]["fork_step"]), int(rows[-1]["n_b"])
        else:
            stage = (runmeta.read_run_meta(self.out_root / name).get("stages") or {}).get(train_ppo.STAGE) or {}
            pb = stage.get(train_ppo.STAGE) or {}
            if stage.get("status") != "done" or pb.get("pilot"):
                return None
            K, n_b = int(pb["fork_step"]), int(pb["steps"])
        out = {f"K+{a}": K + a for a in self.cfg["phaseB"]["eval_always"] if a <= n_b}
        return {**out, LAST: K + n_b}

    def get(self, label: str, seed: int | None, point: str | None, metric: str) -> dict | None:
        key = (label, seed, point, metric)
        if key not in self.cache:
            self.cache[key] = self._load(label, seed, point, metric)
        return self.cache[key]

    def _load(self, label: str, seed: int | None, point: str | None, metric: str) -> dict | None:
        if label == BASE:
            return self._final("base", metric) if metric == METRICS[0] else self._final("base@standard", metric)
        steps = self.steps(label, seed) or {}
        if point not in steps:
            return None
        name = run_name(self.cfg, label, seed)
        found = self._final(f"{name}/{train_opsd.step_name(steps[point])}", metric)
        return found if found is not None else self._own(name, steps[point], metric)


# --------------------------------------------------------------------------------------------- statistics


def _aligned(maps: Sequence[Mapping[str, float]], what: str) -> tuple[list[str], np.ndarray]:
    """The problems of every map (they must be the same ones) and their scores, (len(maps), problems)."""
    ids = sorted(maps[0])
    for m in maps[1:]:
        if set(m) != set(ids):
            raise ValueError(f"{what}: the evals cover different problems ({len(set(m) ^ set(ids))} differ)")
    return ids, np.array([[m[i] for i in ids] for m in maps], dtype=np.float64)


def pick(seeds: Sequence[int], load: Callable[[int, str], object | None]) -> tuple[str | None, dict, str | None]:
    """The metric of one comparison, which pools every seed that has its targets at all (``load(seed, metric)``,
    None when a target is missing): mean@16 when every such seed has them at mean@16, else mean@4 when every one has
    that; else the metric that covers the most of them, the others noted. Returns (metric, {seed: loaded}, note)."""
    found = {m: {s: v for s in seeds if (v := load(s, m)) is not None} for m in METRICS}
    complete = set().union(*found.values())
    if not complete:
        return None, {}, "no seed has every target at mean@16 or at mean@4"
    for m in METRICS:
        if set(found[m]) == complete:
            return m, found[m], None
    m = max(METRICS, key=lambda x: len(found[x]))
    return m, found[m], f"seeds {sorted(complete - set(found[m]))} have every target only at another metric: left out"


def contrast(terms: Sequence[tuple[int, str]], scores: Scores, seeds: Sequence[int], point: str,
             replicates: int, seed: int) -> dict:
    """One contrast at one point (module docstring): per seed and pooled, with the metric pick chose."""

    def load(s: int, metric: str):
        maps = [scores.get(label, s, point, metric) for _, label in terms]
        return maps if all(m is not None for m in maps) else None

    metric, found, note = pick(seeds, load)
    out: dict = {"metric": metric, "per_seed": {}, "pooled": None, **({"note": note} if note else {})}
    if not found:
        return out
    weights = np.array([w for w, _ in terms], dtype=np.float64)
    per_seed = {s: _aligned(maps, f"seed {s} {point}") for s, maps in found.items()}

    def summary(d: np.ndarray) -> dict:
        ci = stats.bootstrap_ci(stats.mean_rows, (d,), replicates, seed)
        return {"estimate": float(d.mean()), "ci": [ci["low"], ci["high"]], "n_problems": int(d.size)}

    for s, (_, x) in per_seed.items():
        out["per_seed"][str(s)] = summary(weights @ x)
    _aligned([dict.fromkeys(ids, 0.0) for ids, _ in per_seed.values()], f"{point}, across seeds")
    pooled = np.mean([weights @ x for _, x in per_seed.values()], axis=0)
    out["pooled"] = {**summary(pooled), "seeds": sorted(per_seed)}
    return out


def accuracy(scores: Scores, label: str, seeds: Sequence[int], point: str) -> dict:
    """A run's MATH-500 accuracy per seed and pooled (the per-problem mean over seeds, then over problems)."""
    metric, found, note = pick(seeds, lambda s, m: scores.get(label, s, point, m))
    if not found:
        return {"metric": None, "per_seed": {}, "pooled": None, "seeds": []}
    ids, x = _aligned(list(found.values()), f"{label} {point}")
    return {"metric": metric, "per_seed": {str(s): float(np.mean(list(m.values()))) for s, m in found.items()},
            "pooled": float(x.mean(axis=0).mean()), "seeds": sorted(found), "n_problems": len(ids),
            **({"note": note} if note else {})}


def base_accuracy(scores: Scores) -> dict:
    """The base model's MATH-500 accuracy (mean@16, else the production eval's mean@4)."""
    for metric in METRICS:
        found = scores.get(BASE, None, None, metric)
        if found is not None:
            return {"metric": metric, "accuracy": float(np.mean(list(found.values()))), "n_problems": len(found)}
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
        per_seed[str(s)] = {"ev_b2": ev_a, "ev_b3": ev_b,
                            "difference": ev_a - ev_b if ev_a is not None and ev_b is not None else None,
                            "ci": [ci["low"], ci["high"]], "n_prompts": len(ids),
                            "files": {k: train_opsd._rel(v) for k, v in paths.items()}}
        if ids0 is None:
            ids0 = ids
        elif ids != ids0:
            raise ValueError(f"seed {s}: other held-out prompts than the other seeds'")
        arrays += [p, a, b]
    out = {"per_seed": per_seed, "pooled": None}
    if arrays:
        ci = stats.bootstrap_ci(ev_difference_rows, arrays, replicates, seed)
        diffs = [v["difference"] for v in per_seed.values()]
        out["pooled"] = {"difference": float(np.mean(diffs)) if None not in diffs else None,
                         "ci": [ci["low"], ci["high"]], "seeds": [int(s) for s in per_seed]}
    return out


def build_report(cfg: Mapping, seeds: Sequence[int], *, replicates: int = 10000, seed: int = 0) -> dict:
    scores = Scores(cfg, seeds)
    pts = points(cfg)
    report: dict = {"seeds": list(seeds), "points": pts, "replicates": replicates, "seed": seed,
                    "percentiles": [2.5, 97.5], "eval": EVAL, "base": base_accuracy(scores), "accuracy": {},
                    "contrasts": {}}
    for label in RUNS:
        report["accuracy"][label] = {point: accuracy(scores, label, seeds, point) for point in pts}
    for name, (group, terms) in CONTRASTS.items():
        report["contrasts"][name] = {"group": group, **{point: contrast(terms, scores, seeds, point, replicates, seed)
                                                        for point in pts}}
    report["h2"] = h2(cfg, seeds, replicates, seed)
    report["sources"] = {f"{k[0]} ({k[1]})": v for k, v in sorted(scores.sources.items())}
    return report


# ------------------------------------------------------------------------------------------------- output


def _cell(x, spec: str = "+.3f") -> str:
    return "n/a" if x is None else format(x, spec)


def _ci(entry: Mapping | None, spec: str = "+.3f") -> str:
    if not entry:
        return "n/a"
    low, high = entry["ci"]
    value = entry.get("estimate", entry.get("difference"))
    return f"{_cell(value, spec)} [{_cell(low, spec)}, {_cell(high, spec)}]"


def markdown(report: Mapping) -> str:
    seeds = [str(s) for s in report["seeds"]]
    lines = ["# Phase B report (pre-registered analysis, v1.4)", "",
             f"MATH-500; paired percentile bootstrap over problems ({report['replicates']} replicates, seed "
             f"{report['seed']}, 95%). Every seed that has a comparison's targets is pooled; mean@16 where all of "
             "them have it, else mean@4.", "",
             "## Accuracy", "", "| run | point | metric | " + " | ".join(f"seed {s}" for s in seeds) + " | pooled |",
             "|---|---|---|" + "---|" * len(seeds) + "---|"]
    base = report["base"]
    lines.append(f"| base | - | {base['metric'] or 'n/a'} | " + " | ".join("" for _ in seeds)
                 + f" | {_cell(base['accuracy'], '.3f')} |")
    for label in RUNS:
        for point in report["points"]:
            a = report["accuracy"][label][point]
            lines.append(f"| {label} | {point} | {a['metric'] or 'n/a'} | "
                         + " | ".join(_cell(a["per_seed"].get(s), ".3f") for s in seeds)
                         + f" | {_cell(a['pooled'], '.3f')} |")
    lines += ["", "## Paired contrasts", "",
              "| group | contrast | point | metric | " + " | ".join(f"seed {s}" for s in seeds) + " | pooled |",
              "|---|---|---|---|" + "---|" * len(seeds) + "---|"]
    notes = []
    for name, c in report["contrasts"].items():
        for point in report["points"]:
            e = c[point]
            lines.append(f"| {c['group']} | {name} | {point} | {e['metric'] or 'n/a'} | "
                         + " | ".join(_ci(e["per_seed"].get(s)) for s in seeds) + f" | {_ci(e['pooled'])} |")
            if e.get("note"):
                notes.append(f"- {name} at {point}: {e['note']}")
    lines += ["", *notes] if notes else []
    h = report["h2"]
    lines += ["", "## H2: EV(b2) - EV(b3) of the critics at K, held-out prompts", "",
              "| seed | EV b2 | EV b3 | difference [95% CI] | prompts |", "|---|---|---|---|---|"]
    for s, e in h["per_seed"].items():
        lines.append(f"| {s} | {_cell(e['ev_b2'], '.3f')} | {_cell(e['ev_b3'], '.3f')} | {_ci(e)} | "
                     f"{e['n_prompts']} |")
    if h["pooled"]:
        lines.append(f"| pooled ({', '.join(map(str, h['pooled']['seeds']))}) | | | {_ci(h['pooled'])} | |")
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
