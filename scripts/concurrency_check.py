#!/usr/bin/env python
"""Can two Phase B runs share the MI300X? Two concurrent pilots' step times against a solo pilot's (v1.5).

  python scripts/concurrency_check.py SOLO_DIR DIR_A DIR_B

Every pilot runs with engine.gpu_memory_utilization=0.25 and phaseB.pilot.steps=6 (README). From each pilot's
metrics.jsonl (step, wall_seconds, finished_at: a step ran over [finished_at - wall_seconds, finished_at]) and
run_meta.json (the pilot's started_at and finished_at): for each of the two concurrent pilots, the steps whose interval
overlaps the other pilot's run, each matched by its step with the solo pilot's. Then:
  ratio        concurrent / solo time per matched step: mean and max
  throughput   2 / the mean ratio: two runs at a time against one after the other
  memory       each pilot's peak GPU memory (peak_gpu_mem_gb: its training process; gpu_mem_used_gb: the device)
  verdict      "two at a time" if the mean ratio <= 1.6 (at least 1.25x the throughput), else "one at a time"
Writes concurrency_check.json next to the solo pilot (in SOLO_DIR). Exit code 0, or 2 when no step can be compared.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from critic_handoff import runmeta, train_opsd

MAX_MEAN_RATIO = 1.6  # two at a time pays when the mean step-time ratio is at most this: 2 / 1.6 = 1.25x
OUTPUT = "concurrency_check.json"
STAGE = "phaseB"


def step_rows(run_dir: Path) -> dict[int, dict]:
    """step -> the pilot's metrics row of a completed step (a stop's row has no wall time)."""
    return {int(r["step"]): r for r in train_opsd.read_rows(run_dir / train_opsd.METRICS)
            if "early_stop" not in r and r.get("wall_seconds") is not None and r.get("finished_at")}


def step_interval(row: Mapping) -> tuple[datetime, datetime]:
    end = datetime.fromisoformat(row["finished_at"])
    return end - timedelta(seconds=float(row["wall_seconds"])), end


def run_interval(run_dir: Path, rows: Mapping[int, Mapping]) -> tuple[datetime, datetime]:
    """The pilot's run: run_meta's started_at to finished_at, else the span of its steps."""
    stage = (runmeta.read_run_meta(run_dir).get("stages") or {}).get(STAGE) or {}
    spans = [step_interval(r) for r in rows.values()]
    start = datetime.fromisoformat(stage["started_at"]) if stage.get("started_at") else min(s for s, _ in spans)
    end = datetime.fromisoformat(stage["finished_at"]) if stage.get("finished_at") else max(e for _, e in spans)
    return start, end


def overlapping(rows: Mapping[int, Mapping], other: tuple[datetime, datetime]) -> list[int]:
    """The steps whose interval overlaps ``other``."""
    return sorted(s for s, r in rows.items() if step_interval(r)[0] < other[1] and other[0] < step_interval(r)[1])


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
    intervals = {d: run_interval(Path(d), rows) for d, rows in pilots.items()}
    steps, ratios = {}, []
    for d, rows in pilots.items():
        other = intervals[next(o for o in pilots if o != d)]
        kept = []
        for s in overlapping(rows, other):
            if s in solo:
                ratio = float(rows[s]["wall_seconds"]) / float(solo[s]["wall_seconds"])
                kept.append({"step": s, "concurrent_s": rows[s]["wall_seconds"], "solo_s": solo[s]["wall_seconds"],
                             "ratio": ratio})
                ratios.append(ratio)
        steps[d] = kept
    if not ratios:
        raise ValueError("no concurrent step overlaps the other pilot's run and has a solo step to match")
    mean = sum(ratios) / len(ratios)
    every = {str(solo_dir): solo, **pilots}
    return {"solo": str(solo_dir), "concurrent": list(pilots), "steps": steps, "n_steps": len(ratios),
            "mean_ratio": mean, "max_ratio": max(ratios), "throughput": 2.0 / mean, "max_mean_ratio": MAX_MEAN_RATIO,
            "peak_gpu_mem_gb": {d: peak(rows, "peak_gpu_mem_gb") for d, rows in every.items()},
            "gpu_mem_used_gb": {d: peak(rows, "gpu_mem_used_gb") for d, rows in every.items()},
            "verdict": "two at a time" if mean <= MAX_MEAN_RATIO else "one at a time",
            "created_at": runmeta.now_iso()}


def report_lines(result: Mapping) -> list[str]:
    lines = [f"concurrency check: {result['n_steps']} concurrent steps against the solo pilot {result['solo']}"]
    for d, kept in result["steps"].items():
        lines.append(f"  {d}: steps {[k['step'] for k in kept]}, ratios {[round(k['ratio'], 2) for k in kept]}")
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
