#!/usr/bin/env python
"""Promote Phase 0's small, decision-making outputs from runs/phase0 into data/ (which is committed).

Copies the stage summaries, timing.json, run_meta.json and pass_rates.jsonl into data/phase0/, and writes
  data/filtered_pool.jsonl  {id, source, level, p_hat}, sorted by id: the keep rule applied to pass_rates.jsonl
                            (1/8 <= p_hat <= 7/8, plus a seeded sample of p_hat == 0 prompts equal to 20% of the
                            kept count), minus the critic held-out prompts below
  data/heldout.json         MATH-500 and GSM8K-test IDs, plus a seeded sample of filtered-pool prompts
                            (promote.critic_heldout_size, default 200) held out for later critic checks
  data/README.md            the provenance block: model, PROMPT_VERSION, grader, git hash, date, pool, gates

The keep rule and seeds come from the filter stage's own config in run_meta.json, so the rebuilt pool matches
summary_filter.json; a mismatch aborts. Promotion is refused if a stage ran under a different PROMPT_VERSION,
grader or model/dataset revisions than the current code and configs (the IDs written to data/ are row indices
and only mean the same questions at the pinned revisions), if teacher/kl/filter are missing or unfinished, or
if the run was limited (a smoke run; --allow_smoke promotes it anyway, e.g. into a scratch --data_dir).

usage: python scripts/promote_phase0.py [--run_dir runs/phase0] [--data_dir data] [--allow_smoke]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

from critic_handoff import data, grading, prompts, runmeta
from critic_handoff.config import (
    DEFAULT_CONFIG,
    dataset_revisions,
    derive_seed,
    load_config,
    resolve_path,
    revisions,
)

logger = logging.getLogger("promote_phase0")

REQUIRED_STAGES = ("teacher", "kl", "filter")
OPTIONAL_STAGES = ("eval",)
COPY_FILES = (
    "summary_teacher.json", "summary_kl.json", "summary_eval_step0.json", "summary_filter.json",
    "timing.json", "run_meta.json", "pass_rates.jsonl",
)
PROV_START, PROV_END = "<!-- provenance:start -->", "<!-- provenance:end -->"


class PromoteError(RuntimeError):
    pass


def check_run(
    meta: Mapping, allow_smoke: bool = False, current_revisions: Mapping[str, str] | None = None
) -> tuple[list[str], list[str]]:
    """(problems that block promotion, warnings). current_revisions defaults to configs/phase0.yaml's pins."""
    if current_revisions is None:
        current_revisions = revisions(load_config(DEFAULT_CONFIG))
    stages = meta.get("stages") or {}
    problems, warnings = [], []
    for name in REQUIRED_STAGES:
        if name not in stages:
            problems.append(f"stage {name!r} is missing from run_meta.json")
        elif stages[name].get("status") != "done":
            problems.append(f"stage {name!r} has status {stages[name].get('status')!r}, not 'done'")
    for name in OPTIONAL_STAGES:
        if stages.get(name, {}).get("status") != "done":
            warnings.append(f"stage {name!r} did not finish; its summary will be missing")
    current_prompt, current_grader = prompts.PROMPT_VERSION, grading.grader_id()
    for name, stage in stages.items():
        if stage.get("prompt_version") != current_prompt:
            problems.append(f"stage {name!r} used PROMPT_VERSION {stage.get('prompt_version')!r}; "
                            f"the code is at {current_prompt!r}")
        if stage.get("grader_id") != current_grader:
            problems.append(f"stage {name!r} used grader {stage.get('grader_id')!r}; current is {current_grader!r}")
        limit = (stage.get("config") or {}).get("limit")
        if limit is not None and not allow_smoke:
            problems.append(f"stage {name!r} ran with limit={limit} (a smoke run); pass --allow_smoke to promote it")
        run_revisions = revisions(stage.get("config") or {})
        for where in sorted(set(run_revisions) | set(current_revisions)):
            if run_revisions.get(where) != current_revisions.get(where):
                problems.append(f"stage {name!r} used {where}.revision {run_revisions.get(where)!r}; "
                                f"configs pin {current_revisions.get(where)!r}")
    return problems, warnings


def _brief(record: Mapping) -> dict:
    return {"id": record["id"], "source": record["source"], "level": record["level"], "p_hat": record["p_hat"]}


def _gate_lines(summaries: Mapping[str, Mapping | None]) -> list[str]:
    lines = []
    for summary in summaries.values():
        for name, g in ((summary or {}).get("gates") or {}).items():
            value = g.get("value")
            shown = f"{value:.4g}" if isinstance(value, (int, float)) else value
            lines.append(f"{name} = {shown} (needs {g['op']} {g['threshold']}): {'PASS' if g['passed'] else 'FAIL'}")
    return lines


def _pct(value: float | None) -> str:
    return f"{100 * value:.2f}%" if isinstance(value, (int, float)) else "n/a"


def render_provenance(p: Mapping) -> str:
    rows = [
        ("Model", f"`{p['model']}` @ `{p['model_revision']}`"),
        ("Datasets", "<br>".join(f"`{path}` @ `{rev}`" for path, rev in p["dataset_revisions"].items())),
        ("PROMPT_VERSION", f"`{p['prompt_version']}` (fingerprint `{p['prompt_fingerprint']}`)"),
        ("Grader", f"`{p['grader_id']}`"),
        ("Git commit (run)", ", ".join(f"`{c}`" for c in p["run_commits"]) or "unknown"),
        ("Git commit (promote)", f"`{p['promote_commit'] or 'unknown'}`"),
        ("Run finished", p["run_finished"] or "unknown"),
        ("Promoted", p["promoted_at"]),
        ("Platform", p["platform"]),
        ("Sampling", p["sampling"]),
        ("Train pool", f"{p['train_pool_size']} prompts (fingerprint `{p['train_pool_fingerprint']}`)"),
        ("Filtered pool", p["pool_line"]),
        ("Recommended layout", p["layout_line"]),
        ("Truncation (filter)", f"{_pct(p['truncation_rate'])} of samples hit max_new_tokens; "
                                f"{_pct(p['truncated_correct_rate'])} were truncated but scored 1 (kept as correct)"),
        ("Gates", "<br>".join(p["gates"]) or "n/a"),
    ]
    lines = ["| | |", "|---|---|", *(f"| {k} | {v} |" for k, v in rows)]
    return "\n".join(lines)


def update_readme(path: Path, block: str) -> None:
    text = path.read_text(encoding="utf-8") if path.exists() else "# data/\n"
    new_block = f"{PROV_START}\n{block}\n{PROV_END}"
    if PROV_START in text and PROV_END in text:
        pattern = re.compile(re.escape(PROV_START) + r".*?" + re.escape(PROV_END), re.DOTALL)
        text = pattern.sub(lambda _: new_block, text, count=1)
    else:
        text = text.rstrip("\n") + "\n\n## Provenance\n\n" + new_block + "\n"
    path.write_text(text, encoding="utf-8")


def promote(run_dir: Path, data_dir: Path, allow_smoke: bool = False, eval_sets: Mapping | None = None) -> dict:
    meta = runmeta.read_run_meta(run_dir)
    if not meta:
        raise PromoteError(f"{run_dir / runmeta.RUN_META} not found")
    problems, warnings = check_run(meta, allow_smoke)
    for w in warnings:
        logger.warning(w)
    if problems:
        raise PromoteError("refusing to promote:\n  - " + "\n  - ".join(problems))

    stages = meta["stages"]
    run_cfg = stages["filter"]["config"]
    seed = int(run_cfg["sampling"]["seed"])
    records = list(data.read_pass_rates(run_dir / "pass_rates.jsonl").values())
    summary_filter = runmeta.read_json(run_dir / "summary_filter.json")
    if not records or summary_filter is None:
        raise PromoteError("pass_rates.jsonl or summary_filter.json is missing or empty")
    pools = data.build_filtered_pool(records, run_cfg["filter"], derive_seed(seed, "filter", "zero_sample"))
    if len(pools["pool"]) != summary_filter["final_pool"]["total"]:
        raise PromoteError(f"rebuilt filtered pool has {len(pools['pool'])} prompts but summary_filter.json says "
                           f"{summary_filter['final_pool']['total']}; pass_rates.jsonl and the summary disagree")
    n_heldout = run_cfg["promote"]["critic_heldout_size"]
    heldout_seed = derive_seed(seed, "promote", "critic_heldout")
    train_pool, critic_heldout = data.split_heldout(pools["pool"], n_heldout, heldout_seed)
    if eval_sets is None:
        eval_sets = data.load_eval_sets(run_cfg)

    phase0_dir = data_dir / "phase0"
    phase0_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in COPY_FILES:
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, phase0_dir / name)
            copied.append(name)
    with open(data_dir / "filtered_pool.jsonl", "w", encoding="utf-8") as f:
        for record in train_pool:
            f.write(json.dumps(_brief(record)) + "\n")
    heldout = {
        "math500": [ex["id"] for ex in eval_sets["math500"]],
        "gsm8k_test": [ex["id"] for ex in eval_sets["gsm8k_test"]],
        "critic_heldout": [_brief(r) for r in critic_heldout],
        "critic_heldout_seed": heldout_seed,
        "revisions": revisions(run_cfg),
        "note": "IDs are row indices at the listed revisions. critic_heldout is sampled from the filtered pool "
                "and excluded from filtered_pool.jsonl.",
    }
    runmeta.atomic_write_json(data_dir / "heldout.json", heldout)

    summary_layout = summary_filter["recommended_layout"]
    train_layout = data.recommended_layout(len(train_pool), run_cfg["filter"])
    layout_line = f"{summary_layout['layout']} (prompts x rollouts, from the {summary_layout['pool_size']}-prompt pool)"
    if train_layout["layout"] != summary_layout["layout"]:
        layout_line += f"; {train_layout['layout']} for the {len(train_pool)}-prompt pool without held-out prompts"
        logger.warning("layout changes once held-out prompts are removed: %s -> %s",
                       summary_layout["layout"], train_layout["layout"])
    plat = stages["filter"].get("platform") or {}
    sampling = run_cfg["sampling"]
    summaries = {name: runmeta.read_json(run_dir / name) for name in ("summary_teacher.json", "summary_kl.json")}
    provenance = {
        "model": run_cfg["model"]["name"],
        "model_revision": run_cfg["model"]["revision"],
        "dataset_revisions": dataset_revisions(run_cfg),
        "truncation_rate": summary_filter.get("truncation_rate"),
        "truncated_correct_rate": summary_filter.get("truncated_correct_rate"),
        "prompt_version": prompts.PROMPT_VERSION,
        "prompt_fingerprint": prompts.prompt_fingerprint(),
        "grader_id": grading.grader_id(),
        "run_commits": sorted({s.get("git", {}).get("commit") for s in stages.values()} - {None}),
        "promote_commit": runmeta.git_info().get("commit"),
        "run_finished": stages["filter"].get("finished_at"),
        "promoted_at": runmeta.now_iso(),
        "platform": (f"{plat.get('backend')} / {plat.get('gpu_name')} x{plat.get('gpu_count')} / "
                     f"torch {plat.get('torch')}"),
        "sampling": (f"T={sampling['temperature']}, top_p={sampling['top_p']}, "
                     f"max_new_tokens={sampling['max_new_tokens']}, seed={sampling['seed']}, thinking off"),
        "train_pool_size": (summary_filter.get("train_pool") or {}).get("n_prompts"),
        "train_pool_fingerprint": (summary_filter.get("train_pool") or {}).get("fingerprint"),
        "pool_line": (f"{len(pools['kept'])} kept + {len(pools['zero_sample'])} p_hat=0 = {len(pools['pool'])}; "
                      f"{len(critic_heldout)} held out for critic checks -> {len(train_pool)} in filtered_pool.jsonl"),
        "layout_line": layout_line,
        "gates": _gate_lines(summaries),
        "copied": copied,
        "smoke": any((s.get("config") or {}).get("limit") is not None for s in stages.values()),
    }
    update_readme(data_dir / "README.md", render_provenance(provenance))
    logger.info("promoted %s -> %s: %d pool prompts, %d critic held-out, copied %s",
                run_dir, data_dir, len(train_pool), len(critic_heldout), ", ".join(copied))
    return provenance


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", default="runs/phase0")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--allow_smoke", action="store_true", help="promote a run that used limit=...")
    args = parser.parse_args(argv)
    try:
        promote(resolve_path(args.run_dir), resolve_path(args.data_dir), allow_smoke=args.allow_smoke)
    except PromoteError as exc:
        print(f"promote_phase0: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
