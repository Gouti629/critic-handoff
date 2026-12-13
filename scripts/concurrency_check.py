#!/usr/bin/env python
"""Can two Phase B runs share the MI300X? Two concurrent pilots' step times against a solo pilot's (v1.5, v1.5.1).

  python scripts/concurrency_check.py SOLO_DIR DIR_A DIR_B

Every pilot runs with phaseB.pilot.steps=8 (README; engine.gpu_memory_utilization is 0.25 in configs/phaseB.yaml).
From each pilot's metrics.jsonl (step, wall_seconds, finished_at: a step ran over [finished_at - wall_seconds,
finished_at]): the other pilot's window is the span of its completed steps, from its first step's start to its last
step's end (never its start-up: the engine load, the pulls, the anchors and H2 contend for almost nothing). For each of
the two concurrent pilots, a step is kept only if its whole interval lies inside the other pilot's window (the edges
included) and the solo pilot has the same step; every other step is listed as dropped, with its reason ("outside the
other pilot's steps" or "no solo step to match"). Each concurrent pilot needs at least MIN_KEPT kept steps. Then:
  ratio        concurrent / solo time per kept step: mean and max
  throughput   2 / the mean ratio: two runs at a time against one after the other
  memory       each pilot's peak GPU memory (peak_gpu_mem_gb: its training process; gpu_mem_used_gb: the device)
  verdict      "two at a time" if the mean ratio <= 1.6 (at least 1.25x the throughput; compared with a tolerance of
               RATIO_TOL, since the mean of ratios of exactly 1.6 can be 1.6000000000000003), else "one at a time"
Writes concurrency_check.json next to the solo pilot (in SOLO_DIR). Exit code 0, or 2 when a pilot has fewer than
MIN_KEPT kept steps (rerun the pilots with more steps) or the folders are not three different pilots.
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
OUTPUT = "concurrency_check.json"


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
    solo = step_rows(solo_dir)
    pilots = {str(dir_a): step_rows(dir_a), str(dir_b): step_rows(dir_b)}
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
                ratio = float(rows[s]["wall_seconds"]) / float(solo[s]["wall_seconds"])
                kept.append({"step": s, "concurrent_s": rows[s]["wall_seconds"], "solo_s": solo[s]["wall_seconds"],
                             "ratio": ratio})
                ratios.append(ratio)
        steps[d] = {"kept": kept, "dropped": dropped}
    few = {d: len(v["kept"]) for d, v in steps.items() if len(v["kept"]) < MIN_KEPT}
    if few:
        detail = "; ".join(
            f"{d}: {n} kept of {len(pilots[d])} steps (dropped: "
            + (", ".join(f"{x['step']} {x['reason']}" for x in steps[d]["dropped"]) or "none") + ")"
            for d, n in few.items())
        raise ValueError(f"each concurrent pilot needs at least {MIN_KEPT} steps that ran inside the other pilot's "
                         f"steps with a solo step to match: {detail}. Rerun the pilots with more steps "
                         "(phaseB.pilot.steps), started as the README says")
    mean = sum(ratios) / len(ratios)
    every = {str(solo_dir): solo, **pilots}
    return {"solo": str(solo_dir), "concurrent": list(pilots), "steps": steps,
            "windows": {d: [w.isoformat() for w in window] for d, window in windows.items()},
            "n_steps": len(ratios), "mean_ratio": mean, "max_ratio": max(ratios), "throughput": 2.0 / mean,
            "max_mean_ratio": MAX_MEAN_RATIO, "ratio_tol": RATIO_TOL,
            "peak_gpu_mem_gb": {d: peak(rows, "peak_gpu_mem_gb") for d, rows in every.items()},
            "gpu_mem_used_gb": {d: peak(rows, "gpu_mem_used_gb") for d, rows in every.items()},
            "verdict": "two at a time" if mean <= MAX_MEAN_RATIO + RATIO_TOL else "one at a time",
            "created_at": runmeta.now_iso()}


def report_lines(result: Mapping) -> list[str]:
    lines = [f"concurrency check: {result['n_steps']} concurrent steps against the solo pilot {result['solo']}"]
    for d, st in result["steps"].items():
        kept = st["kept"]
        lines.append(f"  {d}: kept steps {[k['step'] for k in kept]}, ratios {[round(k['ratio'], 2) for k in kept]}")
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
