#!/usr/bin/env python
"""Common random numbers: do two runs sample the same prompts and the same rollouts, step by step?

  python scripts/crn_check.py runs/phaseA/van-s0 runs/phaseA/sq-s0

Runs with the same train.seed should: prompt order and rollout seeds come from the seed alone, and the step-0 policy
is the same seeded LoRA (B = 0). Per rollout step (a metrics row's rollout_step, the row's step minus 1) it compares
prompt_ids_sha and rollout_sha (rollout.prompt_ids_sha / rollout.rollout_sha), read from the metrics rows when a run
recorded them and recomputed from rollouts/step_XXXX.parquet otherwise (runs from before they were logged). It
reports the first step where the prompts differ and the first where the rollouts differ. Exit code 0 when every
step both runs have matches, 1 when one differs, 2 when they share no step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from critic_handoff import rollout, train_opsd

KEYS = ("prompt_ids_sha", "rollout_sha")


def from_parquet(path: Path) -> dict:
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["prompt_id", "sample_idx", "completion_token_ids"]).to_pylist()
    return {"prompt_ids_sha": rollout.prompt_ids_sha(r["prompt_id"] for r in rows),
            "rollout_sha": rollout.rollout_sha(rows), "from": "parquet"}


def step_hashes(run_dir: Path) -> dict[int, dict]:
    """rollout step -> {prompt_ids_sha, rollout_sha, from}: the metrics rows' values where recorded, else the
    rollout parquet's."""
    out: dict[int, dict] = {}
    for row in train_opsd.read_rows(run_dir / train_opsd.METRICS):
        if row.get("rollout_step") is not None and all(row.get(k) for k in KEYS):
            out[int(row["rollout_step"])] = {**{k: row[k] for k in KEYS}, "from": "metrics"}
    for path in sorted((run_dir / train_opsd.ROLLOUTS_DIR).glob("step_*.parquet")):
        match = train_opsd._INDEXED_RE.fullmatch(path.name)
        if match and int(match.group(1)) not in out:
            out[int(match.group(1))] = from_parquet(path)
    return out


def compare(a: dict[int, dict], b: dict[int, dict]) -> dict:
    common = sorted(set(a) & set(b))
    first = {}
    differ = {}
    for key in KEYS:
        steps = [s for s in common if a[s][key] != b[s][key]]
        differ[key] = steps
        first[key] = steps[0] if steps else None
    return {"steps": common, "first_prompts_differ": first["prompt_ids_sha"],
            "first_rollouts_differ": first["rollout_sha"], "n_prompts_differ": len(differ["prompt_ids_sha"]),
            "n_rollouts_differ": len(differ["rollout_sha"])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts/crn_check.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    args = parser.parse_args(argv)
    a, b = step_hashes(args.run_a), step_hashes(args.run_b)
    result = compare(a, b)
    steps = result["steps"]
    if not steps:
        print(f"no rollout step in common ({args.run_a}: {len(a)} steps, {args.run_b}: {len(b)})", file=sys.stderr)
        return 2
    print(f"rollout steps compared: {len(steps)} ({steps[0]}..{steps[-1]})")
    for what, key, count in (("prompts", "first_prompts_differ", "n_prompts_differ"),
                             ("rollouts", "first_rollouts_differ", "n_rollouts_differ")):
        s = result[key]
        if s is None:
            print(f"{what}: identical at every step")
        else:
            sha = "prompt_ids_sha" if what == "prompts" else "rollout_sha"
            print(f"{what}: first differ at rollout step {s} (metrics row {s + 1}): {a[s][sha]} ({a[s]['from']}) vs "
                  f"{b[s][sha]} ({b[s]['from']}); {result[count]} of {len(steps)} steps differ")
    return 0 if result["first_prompts_differ"] is None and result["first_rollouts_differ"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
