from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

eval_anything = pytest.importorskip("eval_anything")
if not hasattr(eval_anything, "__version__"):
    pytest.skip("eval-anything >= 0.2.0 required", allow_module_level=True)

from critic_handoff import evaluation, prompts  # noqa: E402


def test_load_eval_configs(cfg):
    configs = evaluation.load_eval_configs(cfg)
    assert [c["name"] for c in configs] == ["math500", "gsm8k"]
    with_code = evaluation.load_eval_configs(cfg, with_code=True)
    assert [c["name"] for c in with_code] == ["math500", "gsm8k", "mbpp"]
    assert with_code[-1]["scorer"] == "code_exec"


def test_check_eval_configs_rejects_drift():
    good = {"name": "m", "scorer": "math_verify", "system_prompt": prompts.SYSTEM_PROMPT}
    evaluation.check_eval_configs([good])
    with pytest.raises(ValueError, match="system_prompt"):
        evaluation.check_eval_configs([{**good, "system_prompt": "Think."}])
    with pytest.raises(ValueError, match="max_new_tokens"):
        evaluation.check_eval_configs([{**good, "max_new_tokens": 512}])


@pytest.fixture
def hub_loads(monkeypatch):
    """Record every datasets.load_dataset call eval-anything makes (no download)."""
    from eval_anything.evals import generic

    loads = []

    def recorder(path, *args, **kwargs):
        loads.append((path, args, kwargs))
        return [{"problem": "What is 1+1?", "question": "What is 1+1?", "answer": "#### 2"}]

    monkeypatch.setattr(generic, "load_dataset", recorder)
    return SimpleNamespace(loads=loads, recorder=recorder, generic=generic)


def load_like_quick_eval(eval_configs):
    """What quick_eval does first: GenericEval(...).load_data() for every eval (eval-anything's real code)."""
    from eval_anything.evals.generic import GenericEval

    for c in eval_configs:
        GenericEval(c).load_data()


def test_eval_checkpoint_passes_config_settings_to_quick_eval(cfg, tmp_path, monkeypatch, hub_loads):
    seen = {}

    def fake_quick_eval(model, **kwargs):
        seen.update(kwargs, model=model)
        load_like_quick_eval(kwargs["eval_configs"])
        examples = {"math500": [
            {"example_id": "a", "score": 1.0, "samples": [{"truncated": False, "score": 1.0},
                                                          {"truncated": True, "score": 1.0}]},
            {"example_id": "b", "score": 0.0, "samples": [{"truncated": False, "score": 0.0},
                                                          {"truncated": True, "score": 0.0}]},
        ]}
        results = {"math500": {"score": 0.5, "n": 2, "correct": 1, "incorrect": 1, "errored": 0, "metric": "mean@2",
                               "samples_per_prompt": 2, "failure_types": {},
                               "timing": {"generated_tokens": 100, "generation_seconds": 2.0,
                                          "tokens_per_second": 50.0}}}
        (tmp_path / "quick_eval_2026-12-01_00-00-00.json").write_text(
            json.dumps({"results": results, "examples": examples}), encoding="utf-8")
        return results

    monkeypatch.setattr(eval_anything, "quick_eval", fake_quick_eval)
    llm = object()
    out = evaluation.eval_checkpoint(cfg, llm=llm, output_dir=tmp_path)
    assert seen["model"] is llm
    assert seen["limit"] is None  # quick_eval defaults to 50, so it must be passed explicitly
    assert (seen["batch_size"], seen["max_new_tokens"], seen["temperature"], seen["top_p"], seen["seed"]) == \
        ("all", 1024, 1.0, 1.0, 0)
    assert seen["think"] is False and seen["samples_per_prompt"] == 4 and seen["lora_path"] is None
    assert seen["output_dir"] == str(tmp_path)
    assert out["results_path"].endswith("quick_eval_2026-12-01_00-00-00.json")
    summary = out["summary"]["math500"]
    assert summary["score"] == 0.5 and summary["truncation_rate"] == 0.5
    assert summary["truncated_correct_rate"] == 0.25  # truncated but scored 1: kept as correct
    assert summary["stderr"] == pytest.approx(0.5)

    # eval-anything's own loader received the pinned revisions, and the wrapper was removed afterwards
    pins = {"HuggingFaceH4/MATH-500": cfg["data"]["math500"]["revision"],
            "openai/gsm8k": cfg["data"]["gsm8k"]["revision"]}
    assert [(path, kwargs["revision"]) for path, _, kwargs in hub_loads.loads] == list(pins.items())
    assert hub_loads.generic.load_dataset is hub_loads.recorder
    assert out["dataset_revisions"] == pins

    with pytest.raises(FileNotFoundError):
        evaluation.eval_checkpoint(cfg, adapter_path=tmp_path / "missing", llm=llm)


def test_eval_checkpoint_fails_if_eval_anything_bypasses_the_pin(cfg, monkeypatch, hub_loads):
    monkeypatch.setattr(eval_anything, "quick_eval", lambda model, **kwargs: {})  # never loads through the wrapper
    with pytest.raises(RuntimeError, match="without the pinned revision"):
        evaluation.eval_checkpoint(cfg, llm=object())


def test_unpinned_eval_dataset_is_rejected_before_the_engine_starts(cfg, monkeypatch):
    from critic_handoff import rollout

    monkeypatch.setattr(rollout, "make_llm", lambda *a, **k: pytest.fail("engine must not start"))
    configs = [{"name": "x", "dataset": "someone/unpinned", "question_field": "q", "answer_field": "a"}]
    with pytest.raises(ValueError, match="without a pinned revision"):
        evaluation.eval_checkpoint(cfg, eval_configs=configs)


def test_pin_wrapper_refuses_a_conflicting_revision(hub_loads):
    from eval_anything.evals import generic

    with evaluation.pinned_eval_datasets({"openai/gsm8k": "a" * 40}) as calls:
        generic.load_dataset("openai/gsm8k", "main", split="test")
        generic.load_dataset("not/pinned", split="test")  # passes through untouched, not counted
        with pytest.raises(ValueError, match="conflicts"):
            generic.load_dataset("openai/gsm8k", "main", split="test", revision="main")
    assert calls == {"openai/gsm8k": 1}
    assert hub_loads.loads[0][2]["revision"] == "a" * 40
    assert "revision" not in hub_loads.loads[1][2]


@pytest.fixture
def code_exec(monkeypatch):
    from eval_anything.rewards import code_execution

    modes = []
    monkeypatch.setattr(code_execution, "set_sandbox_mode", modes.append)
    return SimpleNamespace(module=code_execution, modes=modes)


def test_code_evals_refuse_to_run_unsandboxed(code_exec, monkeypatch):
    monkeypatch.setattr(evaluation.shutil, "which", lambda name: None)
    with pytest.raises(evaluation.SandboxError, match="sandbox"):
        evaluation.ensure_code_sandbox(None)
    with pytest.raises(evaluation.SandboxError):
        evaluation.ensure_code_sandbox("docker")
    with pytest.raises(evaluation.SandboxError, match="not allowed"):
        evaluation.ensure_code_sandbox("none")
    assert code_exec.modes == []


def test_docker_sandbox_is_probed(code_exec, monkeypatch):
    monkeypatch.setattr(evaluation.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr=b"no daemon"))
    with pytest.raises(evaluation.SandboxError, match="no daemon"):
        evaluation.ensure_code_sandbox("docker")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stderr=b""))
    assert evaluation.ensure_code_sandbox("docker") == "docker"
    assert code_exec.modes == ["docker"]


def test_bwrap_sandbox_must_pass_the_probe(code_exec, monkeypatch):
    monkeypatch.setattr(evaluation._std_platform, "system", lambda: "Linux")
    monkeypatch.setattr(evaluation.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    monkeypatch.setattr(code_exec.module, "_probe_bwrap", lambda: (False, "userns blocked"))
    with pytest.raises(evaluation.SandboxError, match="userns blocked"):
        evaluation.ensure_code_sandbox(None)
    monkeypatch.setattr(code_exec.module, "_probe_bwrap", lambda: (True, ""))
    assert evaluation.ensure_code_sandbox(None) == "bwrap"
    assert code_exec.modes == ["bwrap"]
