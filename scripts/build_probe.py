#!/usr/bin/env python
"""Build the shared probe set: 64 prompts that no run trains on, each with Phase 0's stored base-model rollout.

  python scripts/build_probe.py --hf_repo USER/REPO     writes data/probe64.parquet and data/probe64.json: commit both

A run's own probe set (probe_set.parquet) is the first 16 rollouts of its step 0: 4 prompts, other ones for every seed,
and trained on at step 0. probe_D on 4 random prompts moves by +-33% with the choice of prompts (+-8% with 64), so it
does not compare across seeds. This file does: train_opsd logs probe64_D on it at every probe step (train.probe_file),
next to probe_D, with the same code (train_opsd.mean_kl). It is measurement only.

Every setting is in configs/phaseA.yaml's probe64 section. The prompts: random.Random(derive_seed(seed, "probe64"))
.sample over the sorted critic_heldout ids of data/heldout.json (never in a training pool), n_prompts of them, sorted.
Each gets its Phase 0 sample sample_idx from <phase0_run_dir>/filter_rollouts/shard_*.parquet (pulled from the Hub if
missing; nothing is generated), student and teacher prompt ids from prompts.py (PROMPT_VERSION, thinking off) with the
pinned Qwen3 tokenizer, and the teacher prompt with thinking on for train.teacher_thinking runs. The manifest records
the prompt ids, the seed, the model revision, the prompt fingerprint and the parquet's sha256; train_opsd refuses a
file whose manifest does not match the run (load_probe_file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from critic_handoff import data, prompts, runmeta, train_opsd
from critic_handoff.config import derive_seed, load_config, resolve_path

logger = logging.getLogger("build_probe")

DEFAULT_CONFIG = "configs/phaseA.yaml"
SHARDS = "filter_rollouts/shard_*.parquet"


def choose(heldout_ids: Sequence[str], n: int, seed: int) -> list[str]:
    """n of the critic_heldout ids: random.Random(derive_seed(seed, "probe64")).sample over the sorted ids, sorted.
    The order of ``heldout_ids`` plays no part."""
    ids = sorted(set(heldout_ids))
    if n > len(ids):
        raise ValueError(f"probe64.n_prompts={n} but data/heldout.json has {len(ids)} critic_heldout prompts")
    return sorted(random.Random(derive_seed(seed, "probe64")).sample(ids, n))


def phase0_samples(phase0_dir: Path, ids: Sequence[str], sample_idx: int) -> dict[str, dict]:
    """The Phase 0 filter rollout (prompt_id, sample_idx, completion_token_ids, finish_reason, reward, num_tokens) of
    each id with ``sample_idx``. Refuses a missing or duplicated sample."""
    import pyarrow.parquet as pq

    shards = sorted(phase0_dir.glob(SHARDS))
    if not shards:
        raise FileNotFoundError(f"no {SHARDS} under {phase0_dir} (pass --hf_repo to pull them)")
    wanted, found = set(ids), {}
    columns = ["prompt_id", "sample_idx", "completion_token_ids", "finish_reason", "reward", "num_tokens"]
    for shard in shards:
        for row in pq.read_table(shard, columns=columns).to_pylist():
            if row["prompt_id"] in wanted and row["sample_idx"] == sample_idx:
                if row["prompt_id"] in found:
                    raise ValueError(f"{row['prompt_id']} has two sample_idx={sample_idx} rows in {phase0_dir}")
                found[row["prompt_id"]] = {**row, "shard": shard.name}
    missing = sorted(wanted - set(found))
    if missing:
        raise ValueError(f"{len(missing)} probe prompts have no Phase 0 sample {sample_idx} in {phase0_dir}: "
                         f"{missing[:5]}")
    return found


def build(cfg: Mapping, *, tokenizer, train_pool: Sequence[Mapping], phase0_dir: Path) -> tuple[list[dict], dict]:
    """The probe rows (train_opsd.probe_file_schema) and the manifest without the file's sha256."""
    pc = cfg["probe64"]
    heldout_path = resolve_path(cfg["train"]["heldout_file"])
    heldout = json.loads(heldout_path.read_text(encoding="utf-8"))
    critic_ids = train_opsd.heldout_ids(heldout.get("critic_heldout"))
    chosen = choose(critic_ids, pc["n_prompts"], pc["seed"])
    trained = {r["id"] for r in train_opsd.read_rows(resolve_path(cfg["train"]["pool_file"]))}
    leaked = sorted(set(chosen) & trained)
    if leaked:
        raise ValueError(f"probe prompts in the training pool {cfg['train']['pool_file']}: {leaked[:5]}")
    by_id = {ex["id"]: ex for ex in train_pool}
    absent = [i for i in chosen if i not in by_id]
    if absent:
        raise ValueError(f"{len(absent)} probe prompts are not in the train pool built from the pinned datasets: "
                         f"{absent[:5]}")
    samples = phase0_samples(phase0_dir, chosen, pc["sample_idx"])
    rows = []
    for pid in chosen:
        ex, sample = by_id[pid], samples[pid]
        teacher = prompts.teacher_messages(ex["question"], ex["solution"])
        student_ids = prompts.encode(prompts.student_messages(ex["question"]), tokenizer)
        teacher_ids = prompts.encode(teacher, tokenizer)
        thinking_ids = prompts.encode(teacher, tokenizer, thinking=True)
        prompts.check_thinking_off(tokenizer.decode(student_ids))
        prompts.check_thinking_off(tokenizer.decode(teacher_ids))
        prompts.check_thinking_on(tokenizer.decode(thinking_ids))
        rows.append({"prompt_id": pid, "sample_idx": pc["sample_idx"], "student_prompt_ids": student_ids,
                     "teacher_prompt_ids": teacher_ids, "completion_token_ids": list(sample["completion_token_ids"]),
                     "source": ex["source"], "level": ex["level"], "teacher_prompt_ids_thinking": thinking_ids})
    manifest = {
        "prompt_ids": chosen, "n_prompts": len(chosen), "seed": pc["seed"], "sample_idx": pc["sample_idx"],
        "selection": 'random.Random(derive_seed(seed, "probe64")).sample(sorted critic_heldout ids, n_prompts), sorted',
        "heldout_file": train_opsd._rel(heldout_path),
        "critic_heldout_ids_sha256": hashlib.sha256(json.dumps(sorted(critic_ids)).encode("utf-8")).hexdigest(),
        "model": cfg["model"]["name"], "model_revision": cfg["model"]["revision"],
        "prompt_version": prompts.PROMPT_VERSION, "prompt_fingerprint": prompts.prompt_fingerprint(),
        "enable_thinking": prompts.ENABLE_THINKING, "teacher_thinking_column": "teacher_prompt_ids_thinking",
        "phase0_run_dir": str(cfg["probe64"]["phase0_run_dir"]),
        "phase0_shards": sorted({s["shard"] for s in samples.values()}),
        "n_rollouts": len(rows), "by_source": {src: sum(r["source"] == src for r in rows)
                                               for src in sorted({r["source"] for r in rows})},
        "phase0_rewards_mean": sum(s["reward"] for s in samples.values()) / len(samples),
        "mean_completion_len": sum(len(r["completion_token_ids"]) for r in rows) / len(rows),
        "n_truncated": sum(s["finish_reason"] == "length" for s in samples.values()),
        "created_at": runmeta.now_iso(),
    }
    return rows, manifest


def write(rows: Sequence[Mapping], manifest: Mapping, out: Path) -> dict:
    """The parquet and its manifest (with the parquet's sha256) next to it; returns the manifest."""
    train_opsd._write_parquet(rows, train_opsd.probe_file_schema(), out)
    full = {**manifest, "file": out.name, "sha256": runmeta.file_sha256(out)}
    runmeta.atomic_write_json(train_opsd.probe_manifest_path(out), full)
    return full


def qwen3_tokenizer(cfg: Mapping):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])


def main(argv: list[str] | None = None, *, tokenizer_factory: Callable = qwen3_tokenizer) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="scripts/build_probe.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides, e.g. probe64.seed=1")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config file (default {DEFAULT_CONFIG})")
    parser.add_argument("--hf_repo", default=None, help="pull Phase 0's filter rollouts from this repo if missing")
    parser.add_argument("--out", default=None, help="output parquet (default train.probe_file)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    out = resolve_path(args.out or cfg["train"]["probe_file"] or "data/probe64.parquet")
    phase0_dir = resolve_path(cfg["probe64"]["phase0_run_dir"])
    if args.hf_repo and not any(phase0_dir.glob(SHARDS)):
        from critic_handoff.train_critic import CriticHub

        CriticHub(args.hf_repo).pull(phase0_dir, phase0_dir, [SHARDS])
    train_pool, _ = data.load_train_pool(cfg)
    rows, manifest = build(cfg, tokenizer=tokenizer_factory(cfg), train_pool=train_pool, phase0_dir=phase0_dir)
    full = write(rows, manifest, out)
    print(f"wrote {out} ({full['n_prompts']} prompts {full['by_source']}, mean completion "
          f"{full['mean_completion_len']:.0f} tokens, sha256 {full['sha256'][:16]}) and "
          f"{train_opsd.probe_manifest_path(out).name}: commit both")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
