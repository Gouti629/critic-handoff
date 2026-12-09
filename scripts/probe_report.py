#!/usr/bin/env python
"""probe64_D, and the run's own probe_D, of a finished Phase A run's saved adapters (one GPU, no vLLM).

  python scripts/probe_report.py --run sqcap-s0 --steps 0 10 20 30 --hf_repo USER/REPO

Step s is the policy after s updates: adapters/step_XXXX, pulled from the Hub with the run's probe_set.parquet,
metrics.jsonl and run_meta.json when they are missing. Step 0 is the base model (a fresh adapter, B = 0). The probes
of step s are the ones the run logged in metrics row s + 1, so --steps 0 10 20 30 gives the probes of rows 1, 11, 21
and 31: whether sqcap-s0's stop at step 31 survives the 64-prompt probe. Both use train_opsd.mean_kl, the trainer's
code; the teacher prompt is the one the run's teacher saw (train.teacher_thinking). Writes <run dir>/probe_report.json:
one row per step with probe64_D, probe_D (when the run's probe set is there) and the probe_D the run recorded.
"""

from __future__ import annotations

import argparse
import copy
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from critic_handoff import checkpoint, rollout, runmeta, train_opsd
from critic_handoff import platform as chplatform
from critic_handoff.config import deep_merge, load_config, resolve_path

logger = logging.getLogger("probe_report")

DEFAULT_CONFIG = "configs/phaseA.yaml"
REPORT = "probe_report.json"


def run_config(run_dir: Path, base: Mapping) -> dict:
    """The run's recorded config (run_meta.json), over ``base`` for keys it predates (train.probe_file and probe64);
    ``base`` alone when the run recorded none."""
    recorded = (((runmeta.read_run_meta(run_dir).get("stages") or {}).get(train_opsd.STAGE) or {}).get("config"))
    if not recorded:
        logger.warning("%s has no %s: using the config file's settings", run_dir, runmeta.RUN_META)
        return copy.deepcopy(dict(base))
    return deep_merge(base, recorded)


def needed_files(run_dir: Path, steps: Sequence[int]) -> list[str]:
    """Hub paths (relative to the run dir) this report needs and the local run dir lacks."""
    out = [f"{train_opsd.ADAPTERS_DIR}/{train_opsd.step_name(s)}/**" for s in steps
           if s > 0 and not (run_dir / train_opsd.ADAPTERS_DIR / train_opsd.step_name(s) /
                             checkpoint.ADAPTER_WEIGHTS).is_file()]
    return out + [name for name in (train_opsd.PROBE_SET, train_opsd.METRICS, runmeta.RUN_META)
                  if not (run_dir / name).is_file()]


def report(cfg: Mapping, run_dir: Path, steps: Sequence[int], model, probe_rows: Sequence[Mapping],
           probe_info: Mapping) -> dict:
    """One row per step: probe64_D on the shared probe, probe_D on the run's own probe set, both by mean_kl."""
    import pyarrow.parquet as pq

    tc = cfg["train"]
    thinking = bool(tc.get("teacher_thinking", False))
    shared = train_opsd.probe_items(probe_rows, thinking)
    own_path = run_dir / train_opsd.PROBE_SET
    own = pq.read_table(own_path).to_pylist() if own_path.is_file() else None
    recorded = {int(r["rollout_step"]): r.get("probe_D") for r in train_opsd.read_rows(run_dir / train_opsd.METRICS)
                if r.get("rollout_step") is not None}
    kl = {"micro_batch_tokens": tc["micro_batch_tokens"], "chunk_size": tc["chunk_size"]}
    rows = []
    for s in sorted(steps):
        adapter = None
        if s > 0:
            adapter = run_dir / train_opsd.ADAPTERS_DIR / train_opsd.step_name(s)
            checkpoint.load_adapter_weights(model, adapter)
        row = {"step": s, "metrics_step": s + 1,
               "adapter": train_opsd._rel(adapter, run_dir) if adapter else None,
               "adapter_sha256": rollout.adapter_sha256(adapter) if adapter else None,
               "probe64_D": train_opsd.mean_kl(model, shared, "probe_D", **kl),
               "probe_D": train_opsd.mean_kl(model, own, "probe_D", **kl) if own else None,
               "probe_D_recorded": recorded.get(s)}
        logger.info("step %d (metrics row %d): probe64_D %s, probe_D %s (recorded %s)", s, s + 1, row["probe64_D"],
                    row["probe_D"], row["probe_D_recorded"])
        rows.append(row)
    return {"run_dir": train_opsd._rel(run_dir), "teacher_thinking": thinking, "probe_file": dict(probe_info),
            "own_probe_set": train_opsd._rel(own_path) if own else None, "rows": rows,
            "device": str(next(model.parameters()).device), "git": runmeta.git_info(),
            "created_at": runmeta.now_iso()}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="scripts/probe_report.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Phase A run, e.g. sqcap-s0 (<trunk_root>/<run>)")
    parser.add_argument("--steps", type=int, nargs="+", required=True, help="policy steps; 0 is the base model")
    parser.add_argument("--trunk_root", default="runs/phaseA")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="settings the run's run_meta.json does not record")
    parser.add_argument("--probe_file", default=None, help="the shared probe (default train.probe_file)")
    parser.add_argument("--hf_repo", default=None, help="pull what is missing from this repo")
    args = parser.parse_args(argv)
    if any(s < 0 for s in args.steps):
        parser.error("--steps must be >= 0")
    run_dir = resolve_path(args.trunk_root) / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.hf_repo:
        missing = needed_files(run_dir, args.steps)
        if missing:
            from critic_handoff.train_critic import CriticHub

            CriticHub(args.hf_repo).pull(run_dir, run_dir.parent, missing)
    cfg = run_config(run_dir, load_config(args.config))
    if args.probe_file:
        cfg["train"]["probe_file"] = args.probe_file
    if not cfg["train"].get("probe_file"):
        parser.error("no probe file: pass --probe_file data/probe64.parquet")
    probe_rows, probe_info = train_opsd.load_probe_file(cfg)
    model = train_opsd.build_policy(cfg, chplatform.device())
    out = report(cfg, run_dir, args.steps, model, probe_rows, probe_info)
    path = runmeta.atomic_write_json(run_dir / REPORT, out)
    for row in out["rows"]:
        print(f"step {row['step']:4d} (row {row['metrics_step']:4d}): probe64_D {row['probe64_D']}, probe_D "
              f"{row['probe_D']} (recorded {row['probe_D_recorded']})")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
