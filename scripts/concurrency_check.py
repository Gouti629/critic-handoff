#!/usr/bin/env python
"""Can two Phase B runs share the MI300X? Two concurrent pilots' step times against a solo pilot's (v1.5 to v1.5.2).

  python scripts/concurrency_check.py SOLO_DIR DIR_A DIR_B

The three pilots are one branch and variant (refused otherwise); the solo pilot and one concurrent pilot share a seed,
and the other concurrent pilot, of another seed, is the load (README: the solo pilot is seed 0, conc-s0 shares its
seed, conc-s1 is the load). Each pilot's seed, branch and variant come from its run_meta.json (stages.phaseB: the
config's train.seed, else the phaseB section's). Every pilot runs with phaseB.pilot.steps=8.

From each pilot's metrics.jsonl (step, wall_seconds, finished_at: a step ran over [finished_at - wall_seconds,
finished_at]): the other pilot's window is the span of its completed steps, from its first step's start to its last
step's end (never its start-up: the engine load, the pulls, the anchors and H2 contend for almost nothing). For each of
the two concurrent pilots, a step is kept only if its whole interval lies inside the other pilot's window (the edges
included) and the solo pilot has the same step; every other step is listed as dropped, with its reason ("outside the
other pilot's steps" or "no solo step to match").

The verdict compares a step only with the same seed's solo step (v1.5.2): two seeds' step times differ by their own
workload (in Phase A, seed 1's mean step time over 8 steps ran 0.96-1.06x seed 0's), which a cross-seed ratio would
add to the contention. So the verdict uses only the concurrent pilots whose seed is the solo pilot's (together at least
MIN_KEPT kept steps); another seed's pilot is the load: its window bounds the other pilot's kept steps, its ratios are
listed as "another seed's steps: not in the verdict", and it needs no kept steps. Then:
  ratio        concurrent / solo time per kept step of the verdict's pilots: mean and max
  throughput   2 / the mean ratio: two runs at a time against one after the other
  memory       each pilot's peak GPU memory (peak_gpu_mem_gb: its training process; gpu_mem_used_gb: the device)
  verdict      "two at a time" if the mean ratio <= 1.6 (at least 1.25x the throughput; compared with a tolerance of
               RATIO_TOL, since the mean of ratios of exactly 1.6 can be 1.6000000000000003), else "one at a time"
Writes concurrency_check.json next to the solo pilot (in SOLO_DIR), naming the pilots the verdict used. Exit code 0, or
2 when the pilots are not three different folders of one branch and variant, when no concurrent pilot shares the solo
pilot's seed, or when the verdict's pilots have fewer than MIN_KEPT kept steps (rerun the pilots with more steps).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from critic_handoff import runmeta, train_opsd

MAX_MEAN_RATIO = 1.6  # two at a time pays when the mean step-time ratio is at most this: 2 / 1.6 = 1.25x
RATIO_TOL = 1e-9  # the comparison's tolerance: floating-point sums of ratios of exactly 1.6 may land just above it
MIN_KEPT = 3  # kept steps each concurrent pilot needs
OUTSIDE, NO_SOLO = "outside the other pilot's steps", "no solo step to match"
LOAD_NOTE = "another seed's steps: not in the verdict"
OUTPUT = "concurrency_check.json"
STAGE = "phaseB"


def identity(run_dir: Path) -> dict:
    """The pilot's seed, branch and variant from its run_meta.json (stages.phaseB): the config's train.seed, else the
    phaseB section's seed; the branch and variant (None for b1; "switch" or "ramp<R>") likewise."""
    stage = (runmeta.read_run_meta(run_dir).get("stages") or {}).get(STAGE) or {}
    cfg, pb = stage.get("config") or {}, stage.get("phaseB") or {}
    seed = (cfg.get("train") or {}).get("seed", pb.get("seed"))
    branch = (cfg.get("phaseB") or {}).get("branch", pb.get("branch"))
    ramp_steps = (cfg.get("phaseB") or {}).get("ramp_steps", pb.get("ramp_steps"))
    if seed is None or branch is None or (branch != "b1" and ramp_steps is None):
        raise ValueError(f"{run_dir}: its run_meta.json does not name the pilot's seed, branch and variant "
                         "(stages.phaseB)")
    variant = None if branch == "b1" else "switch" if ramp_steps == 1 else f"ramp{ramp_steps}"
    return {"seed": int(seed), "branch": branch, "variant": variant}


def step_rows(run_dir: Path) -> dict[int, dict]:
    """step -> the pilot's metrics row of a completed step (a stop's row has no wall time)."""
    return {int(r["step"]): r for r in train_opsd.read_rows(run_dir / train_opsd.METRICS)
            if "early_stop" not in r and r.get("wall_seconds") is not None and r.get("finished_at")}


def step_interval(row: Mapping) -> tuple[datetime, datetime]:
    end = datetime.fromisoformat(row["finished_at"])
    return end - timedelta(seconds=float(row["wall_seconds"])), end


def steps_window(rows: Mapping[int, Mapping]) -> tuple[datetime, datetime]:
    """A pilot's steps: from its first step's start to its last step's end."""
    spans = [step_interval(r) for r in rows.values()]
    return min(start for start, _ in spans), max(end for _, end in spans)


def inside(interval: tuple[datetime, datetime], window: tuple[datetime, datetime]) -> bool:
    """The whole interval lies inside the window, its edges included."""
    return window[0] <= interval[0] and interval[1] <= window[1]


def peak(rows: Mapping[int, Mapping], key: str) -> float | None:
    values = [r[key] for r in rows.values() if r.get(key) is not None]
    return max(values) if values else None


def check(solo_dir: Path, dir_a: Path, dir_b: Path) -> dict:
    """The comparison (module docstring) of the concurrent pilots dir_a and dir_b with the solo pilot solo_dir."""
    if len({Path(d).resolve() for d in (solo_dir, dir_a, dir_b)}) != 3:
        raise ValueError(f"three different pilot folders are needed, got {solo_dir}, {dir_a}, {dir_b}")
    ids = {str(d): identity(Path(d)) for d in (solo_dir, dir_a, dir_b)}
    if len({(i["branch"], i["variant"]) for i in ids.values()}) != 1:
        raise ValueError("the three pilots must be one branch and variant: " + ", ".join(
            f"{d} {i['branch']} {i['variant'] or '(no ramp)'}" for d, i in ids.items()))
    seed = ids[str(solo_dir)]["seed"]
    solo = step_rows(solo_dir)
    pilots = {str(dir_a): step_rows(dir_a), str(dir_b): step_rows(dir_b)}
    verdict_pilots = [d for d in pilots if ids[d]["seed"] == seed]
    if not verdict_pilots:
        raise ValueError(f"no concurrent pilot shares the solo pilot's seed {seed} (they are seeds "
                         f"{[ids[d]['seed'] for d in pilots]}): the verdict compares a step only with the same seed's "
                         "solo step. Run one concurrent pilot with the solo pilot's seed (README)")
    missing = [d for d, rows in {str(solo_dir): solo, **pilots}.items() if not rows]
    if missing:
        raise ValueError(f"no completed pilot step in {missing}")
    windows = {d: steps_window(rows) for d, rows in pilots.items()}
    steps, ratios = {}, []
    for d, rows in pilots.items():
        other = windows[next(o for o in pilots if o != d)]
        kept, dropped = [], []
        for s in sorted(rows):
            if not inside(step_interval(rows[s]), other):
                dropped.append({"step": s, "reason": OUTSIDE})
            elif s not in solo:
                dropped.append({"step": s, "reason": NO_SOLO})
            else:
                kept.append({"step": s, "concurrent_s": rows[s]["wall_seconds"], "solo_s": solo[s]["wall_seconds"],
                             "ratio": float(rows[s]["wall_seconds"]) / float(solo[s]["wall_seconds"])})
        in_verdict = d in verdict_pilots
        if in_verdict:
            ratios += [k["ratio"] for k in kept]
        steps[d] = {"seed": ids[d]["seed"], "in_verdict": in_verdict, "kept": kept, "dropped": dropped,
                    **({} if in_verdict else {"note": LOAD_NOTE})}
    if len(ratios) < MIN_KEPT:
        detail = "; ".join(
            f"{d}: {len(steps[d]['kept'])} kept of {len(pilots[d])} steps (dropped: "
            + (", ".join(f"{x['step']} {x['reason']}" for x in steps[d]["dropped"]) or "none") + ")"
            for d in verdict_pilots)
        raise ValueError(f"the verdict needs at least {MIN_KEPT} steps of the pilots with the solo pilot's seed {seed} "
                         f"that ran inside the other pilot's steps with a solo step to match, {len(ratios)} kept: "
                         f"{detail}. Rerun the pilots with more steps (phaseB.pilot.steps), started as the README says")
    mean = sum(ratios) / len(ratios)
    every = {str(solo_dir): solo, **pilots}
    return {"solo": str(solo_dir), "concurrent": list(pilots), "seed": seed,
            "branch": ids[str(solo_dir)]["branch"], "variant": ids[str(solo_dir)]["variant"],
            "seeds": {d: i["seed"] for d, i in ids.items()}, "verdict_pilots": verdict_pilots,
            "load_pilots": [d for d in pilots if d not in verdict_pilots], "steps": steps,
            "windows": {d: [w.isoformat() for w in window] for d, window in windows.items()},
            "n_steps": len(ratios), "mean_ratio": mean, "max_ratio": max(ratios), "throughput": 2.0 / mean,
            "max_mean_ratio": MAX_MEAN_RATIO, "ratio_tol": RATIO_TOL,
            "peak_gpu_mem_gb": {d: peak(rows, "peak_gpu_mem_gb") for d, rows in every.items()},
            "gpu_mem_used_gb": {d: peak(rows, "gpu_mem_used_gb") for d, rows in every.items()},
            "verdict": "two at a time" if mean <= MAX_MEAN_RATIO + RATIO_TOL else "one at a time",
            "created_at": runmeta.now_iso()}


def report_lines(result: Mapping) -> list[str]:
    kind = " ".join(x for x in (result["branch"], result["variant"]) if x)
    lines = [f"concurrency check ({kind}, seed {result['seed']}): "
             f"{result['n_steps']} concurrent steps of {result['verdict_pilots']} against the solo pilot "
             f"{result['solo']}"]
    for d, st in result["steps"].items():
        kept = st["kept"]
        role = "in the verdict" if st["in_verdict"] else "the load"
        lines.append(f"  {d} (seed {st['seed']}, {role}): kept steps {[k['step'] for k in kept]}, ratios "
                     f"{[round(k['ratio'], 2) for k in kept]}" + (f": {st['note']}" if st.get("note") else ""))
        for x in st["dropped"]:
            lines.append(f"    dropped step {x['step']}: {x['reason']}")
    lines += [f"  time ratio concurrent / solo: mean {result['mean_ratio']:.2f}, max {result['max_ratio']:.2f}",
              f"  implied throughput: {result['throughput']:.2f}x (2 / the mean ratio)",
              "  peak GPU memory (GB, training process / device): " + ", ".join(
                  f"{Path(d).name} {result['peak_gpu_mem_gb'][d]} / {result['gpu_mem_used_gb'][d]}"
                  for d in result["peak_gpu_mem_gb"]),
              f"  verdict: {result['verdict'].upper()} (two at a time if the mean ratio <= {result['max_mean_ratio']})"]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts/concurrency_check.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solo", type=Path, help="the solo pilot's run dir")
    parser.add_argument("dir_a", type=Path, help="a concurrent pilot's run dir")
    parser.add_argument("dir_b", type=Path, help="the other concurrent pilot's run dir")
    args = parser.parse_args(argv)
    try:
        result = check(args.solo, args.dir_a, args.dir_b)
    except ValueError as exc:
        print(f"concurrency_check: {exc}", file=sys.stderr)
        return 2
    runmeta.atomic_write_json(args.solo / OUTPUT, result)
    print("\n".join(report_lines(result)))
    print(f"wrote {args.solo / OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
