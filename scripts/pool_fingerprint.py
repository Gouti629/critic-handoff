#!/usr/bin/env python
"""Fingerprint v2 of the training pools: ids, answers, questions AND reference solutions, from the pinned datasets.

  python scripts/pool_fingerprint.py              writes data/pool_fingerprint_v2.json (commit it)
  python scripts/pool_fingerprint.py --check      recomputes and compares with the committed file (exit 1 if different)

data.pool_fingerprint (v1) hashes id, answer and question only. The reference solutions are the teacher's input
(Phase A, and B1 plus the ramp in Phase B), so a loader or library change could alter them unseen. The file holds,
for the whole train pool, the pool file's prompts (the 5,117-prompt filtered pool) and the Phase A pool (minus
train.exclude_ids: 5,116 prompts), both fingerprints, plus the dataset revisions and the `datasets` version used.
Phase A (train_opsd.load_pool), the critic's held-out generation and the Phase B trainer compute the same values
when they load the pool and refuse to start if one differs (data.check_pool_fingerprints).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from importlib import metadata

from critic_handoff import data, runmeta, train_opsd
from critic_handoff.config import dataset_revisions, load_config, resolve_path

DEFAULT_CONFIG = "configs/phaseA.yaml"


def compute(cfg) -> dict:
    tc = cfg["train"]
    train_pool, train_stats = data.load_train_pool(cfg)
    records = train_opsd.read_rows(resolve_path(tc["pool_file"]))
    try:
        datasets_version = metadata.version("datasets")
    except metadata.PackageNotFoundError:
        datasets_version = None
    return {
        "version": 2,
        "fields": ["id", "answer", "question", "solution"],
        "pools": train_opsd.pool_fingerprints(train_pool, records, tc["exclude_ids"]),
        "pool_file": tc["pool_file"],
        "excluded_ids": sorted(tc["exclude_ids"]),
        "dataset_revisions": dataset_revisions(cfg),
        "datasets_version": datasets_version,
        "train_pool": {key: train_stats.get(key) for key in ("n_prompts", "by_source", "math_rows_skipped",
                                                              "duplicates_dropped", "contaminated")},
        "created_at": runmeta.now_iso(),
    }


def differences(committed: dict, now: dict) -> list[str]:
    out = []
    if committed.get("dataset_revisions") != now["dataset_revisions"]:
        out.append(f"dataset_revisions: committed {committed.get('dataset_revisions')}, now {now['dataset_revisions']}")
    for name, entry in now["pools"].items():
        then = (committed.get("pools") or {}).get(name) or {}
        for field in ("key", "n_prompts", "fingerprint", "fingerprint_v2"):
            if then.get(field) != entry[field]:
                out.append(f"{name}.{field}: committed {then.get(field)!r}, now {entry[field]!r}")
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="scripts/pool_fingerprint.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config file (default {DEFAULT_CONFIG})")
    parser.add_argument("--out", default=data.POOL_FINGERPRINTS, help="output file")
    parser.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    now = compute(cfg)
    out = resolve_path(args.out)
    if args.check:
        committed = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None
        if committed is None:
            print(f"{out} does not exist", file=sys.stderr)
            return 1
        diffs = differences(committed, now)
        for line in diffs:
            print(line, file=sys.stderr)
        print("OK: the pools match" if not diffs else f"{len(diffs)} differences (datasets {now['datasets_version']} "
              f"now, {committed.get('datasets_version')} committed)")
        return 1 if diffs else 0
    runmeta.atomic_write_json(out, now)
    for name, entry in now["pools"].items():
        print(f"{name}: {entry['n_prompts']} prompts, fingerprint {entry['fingerprint']}, v2 {entry['fingerprint_v2']}")
    print(f"wrote {out} (datasets {now['datasets_version']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
