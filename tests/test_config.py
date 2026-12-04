from __future__ import annotations

import pytest

from critic_handoff import config as C
from critic_handoff import prompts


def test_fixed_settings_live_in_base_yaml(cfg):
    assert cfg["model"]["name"] == "Qwen/Qwen3-1.7B"
    assert cfg["model"]["enable_thinking"] is False
    assert cfg["model"]["dtype"] == "bfloat16"
    assert cfg["model"]["attn_implementation"] == "sdpa"
    assert cfg["sampling"] == {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 2048, "seed": 0}
    assert cfg["engine"]["max_model_len"] == 4096
    assert cfg["eval"]["samples_per_prompt"] == 4
    assert cfg["eval"]["batch_size"] == "all"
    f = cfg["filter"]
    assert (f["samples_per_prompt"], f["p_hat_min"], f["p_hat_max"], f["zero_fraction"]) == (8, 1 / 8, 7 / 8, 0.2)
    assert cfg["teacher_check"] == {"num_prompts": 500, "samples_per_prompt": 8}
    assert cfg["gates"] == {"min_pass_gap_points": 10.0, "min_mean_token_kl": 0.01, "max_answer_kl_share": 0.5}
    assert 4 <= cfg["grading"]["num_workers"] <= 8  # each worker imports torch via eval-anything


# Pinned 2026-12-02. Changing a pin must be deliberate: it re-points every row-index ID (and promote refuses
# runs made under other pins), so it also means editing this test.
PINNED = {
    "model": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "data.gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "data.math_train": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "data.math500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "data.mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
}


def test_model_and_datasets_are_pinned(cfg):
    assert C.revisions(cfg) == PINNED
    assert C.dataset_revisions(cfg) == {
        "openai/gsm8k": PINNED["data.gsm8k"],
        "EleutherAI/hendrycks_math": PINNED["data.math_train"],
        "HuggingFaceH4/MATH-500": PINNED["data.math500"],
        "google-research-datasets/mbpp": PINNED["data.mbpp"],
    }


@pytest.mark.parametrize("key", ["model.revision", "data.gsm8k.revision", "data.math500.revision"])
@pytest.mark.parametrize("bad", ["null", "main", "740312a", "740312ADD88F781978C0658806C59BC2815B9866"])
def test_unpinned_revisions_are_rejected(key, bad):
    with pytest.raises(C.ConfigError, match="40-character Hub commit hash"):
        C.load_config("configs/phase0.yaml", [f"{key}={bad}"])


def test_phase0_inherits_and_deep_merges(cfg):
    assert cfg["run_dir"] == "runs/phase0"
    assert cfg["limit"] is None
    assert cfg["filter"]["shard_size"] == 2000  # from phase0.yaml ...
    assert cfg["filter"]["samples_per_prompt"] == 8  # ... merged with base.yaml's filter section
    assert cfg["promote"]["critic_heldout_size"] == 200
    assert "base" not in cfg


def test_overrides_are_typed():
    cfg = C.load_config("configs/phase0.yaml", ["limit=20", "run_dir=runs/smoke", "sampling.top_p=1e-1",
                                                "engine.enable_prefix_caching=false", "filter.layouts=[]"])
    assert cfg["limit"] == 20
    assert cfg["run_dir"] == "runs/smoke"
    assert cfg["sampling"]["top_p"] == pytest.approx(0.1)
    assert cfg["engine"]["enable_prefix_caching"] is False
    assert cfg["filter"]["layouts"] == []


@pytest.mark.parametrize("override", ["sampling.temprature=0.5", "nope=1", "sampling.seed.x=1", "noequals"])
def test_bad_overrides_fail_loudly(override):
    with pytest.raises(C.ConfigError):
        C.load_config("configs/phase0.yaml", [override])


def test_thinking_cannot_be_switched_on_by_config():
    assert prompts.ENABLE_THINKING is False
    with pytest.raises(C.ConfigError, match="PROMPT_VERSION"):
        C.load_config("configs/phase0.yaml", ["model.enable_thinking=true"])


def test_inheritance_lists_replace_and_cycles_fail(tmp_path):
    (tmp_path / "a.yaml").write_text("x: {keep: 1, items: [1, 2]}\ny: 1\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("base: a.yaml\nx: {items: [3]}\n", encoding="utf-8")
    assert C.load_yaml(tmp_path / "b.yaml") == {"x": {"keep": 1, "items": [3]}, "y": 1}

    (tmp_path / "c.yaml").write_text("base: d.yaml\n", encoding="utf-8")
    (tmp_path / "d.yaml").write_text("base: c.yaml\n", encoding="utf-8")
    with pytest.raises(C.ConfigError, match="cycle"):
        C.load_yaml(tmp_path / "c.yaml")


def test_cli_get(capsys):
    assert C.main(["configs/phase0.yaml", "--get", "model.name"]) == 0
    assert capsys.readouterr().out.strip() == "Qwen/Qwen3-1.7B"
    assert C.main(["limit=5", "--get", "limit"]) == 0
    assert capsys.readouterr().out.strip() == "5"
    assert C.main(["--get", "model.enable_thinking"]) == 0
    assert capsys.readouterr().out.strip() == "false"


def test_derive_seed_is_stable_and_stream_specific():
    a = C.derive_seed(0, "filter", "sample", "gsm8k-train-1")
    assert a == C.derive_seed(0, "filter", "sample", "gsm8k-train-1")
    assert a != C.derive_seed(0, "filter", "sample", "gsm8k-train-2")
    assert a != C.derive_seed(1, "filter", "sample", "gsm8k-train-1")
    assert 0 <= a < 2**31


def test_resolve_path_is_repo_relative():
    assert C.resolve_path("configs/base.yaml").is_file()
