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


def test_eval_checkpoint_passes_config_settings_to_quick_eval(cfg, tmp_path, monkeypatch):
    seen = {}

    def fake_quick_eval(model, **kwargs):
        seen.update(kwargs, model=model)
        examples = {"math500": [
            {"example_id": "a", "score": 1.0, "samples": [{"truncated": False}, {"truncated": True}]},
            {"example_id": "b", "score": 0.0, "samples": [{"truncated": False}, {"truncated": False}]},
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
    assert summary["score"] == 0.5 and summary["truncation_rate"] == 0.25
    assert summary["stderr"] == pytest.approx(0.5)

    with pytest.raises(FileNotFoundError):
        evaluation.eval_checkpoint(cfg, adapter_path=tmp_path / "missing", llm=llm)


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
