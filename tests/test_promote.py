from __future__ import annotations

import copy
import json
import shutil

import pytest

from conftest import ROOT, load_script
from critic_handoff import data, grading, prompts, runmeta
from critic_handoff.config import revisions

promote = load_script("promote_phase0")
phase0 = load_script("phase0")

EVAL_SETS = {"math500": [{"id": f"math500-{i}"} for i in range(3)],
             "gsm8k_test": [{"id": f"gsm8k-test-{i}"} for i in range(2)]}


def make_records(n=400):
    return [{"id": f"gsm8k-train-{i}" if i % 2 else f"math-train-algebra-{i}", "source": "gsm8k" if i % 2 else "math",
             "level": None if i % 2 else 4, "n": 8, "k": i % 9, "p_hat": (i % 9) / 8, "n_truncated": i % 2,
             "n_truncated_correct": int(i % 2 and i % 9 > 0), "mean_tokens": 100.0, "shard": 0} for i in range(n)]


def make_run(tmp_path, cfg, records, *, prompt_version=None, grader_id=None, limit=None, gsm8k_revision=None,
             stages=("teacher", "kl", "eval", "filter")):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = copy.deepcopy(cfg)
    cfg["limit"] = limit
    if gsm8k_revision:
        cfg["data"]["gsm8k"]["revision"] = gsm8k_revision
    for stage in stages:
        runmeta.write_stage_meta(run_dir, {
            "stage": stage, "status": "done", "config": cfg, "git": {"commit": "abc123"},
            "prompt_version": prompt_version or prompts.PROMPT_VERSION,
            "grader_id": grader_id or grading.grader_id(),
            "platform": {"backend": "rocm", "gpu_name": "MI300X", "gpu_count": 1, "torch": "2.8"},
            "finished_at": "2026-12-01T00:00:00+00:00",
        })
    data.append_jsonl(run_dir / "pass_rates.jsonl", records)
    runmeta.atomic_write_json(run_dir / "summary_filter.json",
                              phase0.summarize_filter(records, cfg, {"n_prompts": len(records), "fingerprint": "fp"}))
    runmeta.atomic_write_json(run_dir / "summary_teacher.json", {"gates": {"pass_gap_points": {
        "value": 15.0, "threshold": 10.0, "op": ">=", "passed": True}}})
    runmeta.atomic_write_json(run_dir / "summary_kl.json", {"gates": {"mean_token_kl": {
        "value": 0.03, "threshold": 0.01, "op": ">=", "passed": True}}})
    runmeta.atomic_write_json(run_dir / "timing.json", {"teacher": {"wall_seconds": 1.0}})
    return run_dir


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    shutil.copy(ROOT / "data" / "README.md", d / "README.md")
    return d


def test_promote_builds_pool_heldout_and_provenance(cfg, tmp_path, data_dir):
    records = make_records()
    run_dir = make_run(tmp_path, cfg, records)
    provenance = promote.promote(run_dir, data_dir, eval_sets=EVAL_SETS)

    pool = [json.loads(line) for line in (data_dir / "filtered_pool.jsonl").read_text(encoding="utf-8").splitlines()]
    heldout = json.loads((data_dir / "heldout.json").read_text(encoding="utf-8"))
    full = data.build_filtered_pool(records, cfg["filter"], phase0.derive_seed(0, "filter", "zero_sample"))["pool"]
    assert len(heldout["critic_heldout"]) == 200
    assert len(pool) == len(full) - 200
    assert set(pool[0]) == {"id", "source", "level", "p_hat"}
    assert [r["id"] for r in pool] == sorted(r["id"] for r in pool)
    pool_ids = {r["id"] for r in pool}
    assert not pool_ids & {r["id"] for r in heldout["critic_heldout"]}
    assert pool_ids | {r["id"] for r in heldout["critic_heldout"]} == {r["id"] for r in full}
    assert all(0 < r["p_hat"] < 1 or r["p_hat"] == 0 for r in pool)
    assert heldout["math500"] == ["math500-0", "math500-1", "math500-2"]
    assert heldout["gsm8k_test"] == ["gsm8k-test-0", "gsm8k-test-1"]
    assert heldout["revisions"] == revisions(cfg)  # the commits the row-index IDs refer to

    copied = sorted(p.name for p in (data_dir / "phase0").iterdir())
    assert copied == sorted(["pass_rates.jsonl", "run_meta.json", "summary_filter.json", "summary_kl.json",
                             "summary_teacher.json", "timing.json"])
    readme = (data_dir / "README.md").read_text(encoding="utf-8")
    assert "Not promoted yet" not in readme
    assert f"`{prompts.PROMPT_VERSION}`" in readme and "`abc123`" in readme and grading.grader_id() in readme
    assert f"`Qwen/Qwen3-1.7B` @ `{cfg['model']['revision']}`" in readme
    assert f"`openai/gsm8k` @ `{cfg['data']['gsm8k']['revision']}`" in readme
    sf = runmeta.read_json(run_dir / "summary_filter.json")
    assert (sf["truncation_rate"], sf["truncated_correct_rate"]) == (200 / 3200, 178 / 3200)
    assert "6.25% of samples hit max_new_tokens; 5.56% were truncated but scored 1 (kept as correct)" in readme
    assert "pass_gap_points = 15 (needs >= 10.0): PASS" in readme
    assert readme.count(promote.PROV_START) == 1
    assert provenance["smoke"] is False

    # promoting again is idempotent
    promote.promote(run_dir, data_dir, eval_sets=EVAL_SETS)
    assert (data_dir / "README.md").read_text(encoding="utf-8").count(promote.PROV_START) == 1
    assert [json.loads(x) for x in (data_dir / "filtered_pool.jsonl").read_text(encoding="utf-8").splitlines()] == pool


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"prompt_version": "v0"}, "PROMPT_VERSION"),
        ({"grader_id": "some.other.grader|x"}, "grader"),
        ({"limit": 20}, "smoke"),
        ({"stages": ("teacher", "filter")}, "'kl' is missing"),
        ({"gsm8k_revision": "0" * 40}, r"data\.gsm8k\.revision"),  # a run under other pins re-points the IDs
    ],
)
def test_promote_refuses(cfg, tmp_path, data_dir, kwargs, match):
    run_dir = make_run(tmp_path, cfg, make_records(), **kwargs)
    with pytest.raises(promote.PromoteError, match=match):
        promote.promote(run_dir, data_dir, eval_sets=EVAL_SETS)
    assert not (data_dir / "filtered_pool.jsonl").exists()


def test_smoke_runs_can_be_promoted_explicitly(cfg, tmp_path, data_dir):
    run_dir = make_run(tmp_path, cfg, make_records(60), limit=60)
    provenance = promote.promote(run_dir, data_dir, allow_smoke=True, eval_sets=EVAL_SETS)
    assert provenance["smoke"] is True
    heldout = json.loads((data_dir / "heldout.json").read_text(encoding="utf-8"))
    assert len(heldout["critic_heldout"]) <= 60


def test_promote_refuses_when_pass_rates_and_summary_disagree(cfg, tmp_path, data_dir):
    run_dir = make_run(tmp_path, cfg, make_records())
    summary = runmeta.read_json(run_dir / "summary_filter.json")
    summary["final_pool"]["total"] += 1
    runmeta.atomic_write_json(run_dir / "summary_filter.json", summary)
    with pytest.raises(promote.PromoteError, match="disagree"):
        promote.promote(run_dir, data_dir, eval_sets=EVAL_SETS)
