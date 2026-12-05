"""evaluation.py against eval-anything's REAL quick_eval, with a fake vLLM engine and a recording grader (CPU)."""

from __future__ import annotations

import subprocess
import sys
import types
from collections import Counter
from types import SimpleNamespace

import pytest

from conftest import StubChatTokenizer, needs_math_verify

eval_anything = pytest.importorskip("eval_anything")
if not hasattr(eval_anything, "__version__"):
    pytest.skip("eval-anything >= 0.2.0 required", allow_module_level=True)

from critic_handoff import evaluation, prompts  # noqa: E402
from critic_handoff.data import last_boxed  # noqa: E402

ROWS = {  # one example per eval set; the right answer is 2
    "HuggingFaceH4/MATH-500": [{"problem": "What is 1+1?", "answer": "2", "level": 1}],
    "openai/gsm8k": [{"question": "What is 1+1?", "answer": "One plus one.\n#### 2"}],
}


@pytest.fixture
def hub_loads(monkeypatch):
    """Record every datasets.load_dataset call eval-anything makes (no download)."""
    from eval_anything.evals import generic

    loads = []

    def recorder(path, *args, **kwargs):
        loads.append((path, args, kwargs))
        return [dict(r) for r in ROWS.get(path, [])]

    monkeypatch.setattr(generic, "load_dataset", recorder)
    return SimpleNamespace(loads=loads, recorder=recorder, generic=generic)


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeEngine:
    """Just enough of vllm.LLM for eval-anything: sample j of every prompt answers \\boxed{j}; sample 0 is cut off."""

    llm_engine = object()  # eval-anything detects the vLLM backend by this attribute

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = []

    def get_tokenizer(self):
        return StubChatTokenizer()

    def generate(self, prompts_, sampling_params, **kwargs):
        self.calls.append((prompts_, sampling_params))
        if self.fail:
            raise RuntimeError("CUDA error: device-side assert triggered")
        def sample(j):
            return SimpleNamespace(text=f"work \\boxed{{{j}}}", token_ids=[1, 2, 3],
                                   finish_reason="length" if j == 0 else "stop")

        return [SimpleNamespace(outputs=[sample(j) for j in range(sampling_params.n)]) for _ in prompts_]


class FakeGrader:
    """Stands in for GradingPool: records every scorer call quick_eval makes, compares the last box."""

    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on
        self.calls = []

    def score(self, output, ground_truth, **kwargs):
        self.calls.append((output, ground_truth, kwargs))
        if self.fail_on and self.fail_on in output:
            raise RuntimeError("scorer exploded")
        gold = ground_truth.split(kwargs["delimiter"])[-1].strip() if kwargs.get("delimiter") else ground_truth
        correct = last_boxed(output) == gold
        return (1.0 if correct else 0.0), {"parsed": last_boxed(output), "status": "parsed",
                                          "failure_type": "correct" if correct else "wrong_answer"}

    def counts(self):
        return {"graded": len(self.calls), "timeouts": 0, "crashes": 0}


@pytest.fixture
def fake_vllm(monkeypatch, hub_loads):
    """eval-anything's real quick_eval runs on CPU: fake vllm module, no math-verify import check."""
    from eval_anything.rewards import scorers

    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    # quick_eval imports math-verify up front; scoring itself goes to the grader passed to eval_checkpoint.
    monkeypatch.setattr(scorers, "_load_math_verify", lambda: None)
    return hub_loads


def test_load_eval_configs(cfg):
    configs = evaluation.load_eval_configs(cfg)
    assert [c["name"] for c in configs] == ["math500", "gsm8k"]
    with_code = evaluation.load_eval_configs(cfg, with_code=True)
    assert [c["name"] for c in with_code] == ["math500", "gsm8k", "mbpp"]
    assert with_code[-1]["scorer"] == "code_exec"


def test_summarize_eval_reports_accuracy_on_finished_samples():
    results = {"m": {"metric": "mean@2", "score": 0.75, "n": 2}, "cut": {"metric": "mean@1", "score": 1.0, "n": 1}}
    examples = {
        "m": [{"score": 0.5, "samples": [{"truncated": True, "score": 1.0}, {"truncated": False, "score": 0.0}]},
              {"score": 1.0, "samples": [{"truncated": False, "score": 1.0}, {"truncated": False, "score": 1.0}]}],
        "cut": [{"score": 1.0, "samples": [{"truncated": True, "score": 1.0}]}],
    }
    summary = evaluation.summarize_eval(results, examples)
    m = summary["m"]
    assert m["finished_accuracy"] == pytest.approx(2 / 3)  # correct among the 3 samples that were not cut off
    assert (m["truncation_rate"], m["truncated_correct_rate"]) == (0.25, 0.25)
    assert summary["cut"]["finished_accuracy"] is None  # every sample truncated
    assert "finished_accuracy" not in evaluation.summarize_eval(results)["m"]  # needs per-example results


def test_check_eval_configs_rejects_drift():
    good = {"name": "m", "scorer": "math_verify", "system_prompt": prompts.SYSTEM_PROMPT}
    evaluation.check_eval_configs([good])
    with pytest.raises(ValueError, match="system_prompt"):
        evaluation.check_eval_configs([{**good, "system_prompt": "Think."}])
    with pytest.raises(ValueError, match="max_new_tokens"):
        evaluation.check_eval_configs([{**good, "max_new_tokens": 512}])


# ------------------------------------------------------------------------------- the real quick_eval


def test_quick_eval_scores_through_the_pool_with_config_settings(cfg, tmp_path, monkeypatch, fake_vllm):
    from eval_anything.rewards import scorers

    original_scorer = scorers.SCORERS["math_verify"]
    seen = {}
    real_quick_eval = eval_anything.quick_eval

    def spy(model, **kwargs):
        seen.update(kwargs, model=model)
        return real_quick_eval(model, **kwargs)

    monkeypatch.setattr(eval_anything, "quick_eval", spy)
    engine, grader = FakeEngine(), FakeGrader()
    out = evaluation.eval_checkpoint(cfg, llm=engine, grader=grader, output_dir=tmp_path)

    assert seen["model"] is engine
    assert seen["limit"] is None  # quick_eval defaults to 50, so it must be passed explicitly
    assert (seen["batch_size"], seen["max_new_tokens"], seen["temperature"], seen["top_p"], seen["seed"]) == \
        ("all", cfg["sampling"]["max_new_tokens"], 1.0, 1.0, 0)
    assert seen["think"] is False and seen["samples_per_prompt"] == 4 and seen["lora_path"] is None
    assert [sp.n for _, sp in engine.calls] == [4, 4]  # one generate call per eval, mean@4

    # quick_eval's math_verify scorer WAS the pool: every sample of both evals went through grader.score,
    # with eval-anything's own arguments (the GSM8K delimiter included); the original scorer is restored.
    assert len(grader.calls) == 8
    assert sum(1 for *_, kw in grader.calls if kw.get("delimiter") == "####") == 4
    assert scorers.SCORERS["math_verify"] is original_scorer
    assert out["grading"]["by_eval"] == {"math500": {"scorer_calls": 4, "timeouts": 0, "crashes": 0},
                                         "gsm8k": {"scorer_calls": 4, "timeouts": 0, "crashes": 0}}

    for name in ("math500", "gsm8k"):  # sample 2 answers \boxed{2}: mean@4 = 0.25
        assert out["results"][name]["score"] == 0.25 and out["results"][name]["metric"] == "mean@4"
        assert out["summary"][name]["truncation_rate"] == 0.25
        assert out["summary"][name]["truncated_correct_rate"] == 0.0  # the cut-off sample 0 is wrong here
    assert out["results_path"] and out["results_path"].startswith(str(tmp_path))

    pins = {"HuggingFaceH4/MATH-500": cfg["data"]["math500"]["revision"],
            "openai/gsm8k": cfg["data"]["gsm8k"]["revision"]}
    assert [(path, kwargs["revision"]) for path, _, kwargs in fake_vllm.loads] == list(pins.items())
    assert fake_vllm.generic.load_dataset is fake_vllm.recorder
    assert out["dataset_revisions"] == pins

    with pytest.raises(FileNotFoundError):
        evaluation.eval_checkpoint(cfg, adapter_path=tmp_path / "missing", llm=engine, grader=grader)


def test_swallowed_generation_errors_fail_the_eval(cfg, fake_vllm):
    """quick_eval prints a generation exception and scores the chunk as empty output; that must not pass."""
    with pytest.raises(evaluation.EvalError, match=r"math500: n=1, generated_tokens=0, errored=0") as info:
        evaluation.eval_checkpoint(cfg, llm=FakeEngine(fail=True), grader=FakeGrader())
    assert "gsm8k: n=1, generated_tokens=0" in str(info.value)


def test_swallowed_scoring_errors_fail_the_eval(cfg, fake_vllm):
    """quick_eval counts a scorer exception as `errored` and moves on; that must not pass either."""
    with pytest.raises(evaluation.EvalError, match=r"math500: n=1, generated_tokens=12, errored=1"):
        evaluation.eval_checkpoint(cfg, llm=FakeEngine(), grader=FakeGrader(fail_on="\\boxed{3}"))


def test_an_empty_eval_set_fails_the_eval(cfg, fake_vllm, monkeypatch):
    monkeypatch.setitem(ROWS, "HuggingFaceH4/MATH-500", [])
    with pytest.raises(evaluation.EvalError, match=r"math500: n=0, generated_tokens=0, errored=0"):
        evaluation.eval_checkpoint(cfg, llm=FakeEngine(), grader=FakeGrader())


def test_scoring_outside_the_pool_fails_the_eval(cfg, monkeypatch, fake_vllm):
    """A quick_eval that loads the data but scores without the pooled scorer is caught per eval."""
    from eval_anything.evals.generic import GenericEval

    def scores_nothing(model, eval_configs, callback, **kwargs):
        results = {}
        for c in eval_configs:
            n = len(GenericEval(c).load_data())
            callback({"eval": c["name"], "done": n, "total": n, "score_so_far": 0.0})
            results[c["name"]] = {"n": n, "errored": 0, "score": 0.0, "timing": {"generated_tokens": 5}}
        return results

    monkeypatch.setattr(eval_anything, "quick_eval", scores_nothing)
    with pytest.raises(evaluation.EvalError, match="math500: eval-anything never called the pooled math_verify"):
        evaluation.eval_checkpoint(cfg, llm=FakeEngine(), grader=FakeGrader())


def test_eval_checkpoint_fails_if_eval_anything_bypasses_the_pin(cfg, monkeypatch, hub_loads):
    monkeypatch.setattr(eval_anything, "quick_eval", lambda model, **kwargs: {})  # never loads through the wrapper
    with pytest.raises(evaluation.EvalError, match="without the pinned revision"):
        evaluation.eval_checkpoint(cfg, llm=object(), grader=FakeGrader())


def test_unpinned_eval_dataset_is_rejected_before_anything_starts(cfg, monkeypatch):
    from critic_handoff import grading, rollout

    monkeypatch.setattr(rollout, "make_llm", lambda *a, **k: pytest.fail("engine must not start"))
    monkeypatch.setattr(grading, "GradingPool", lambda *a, **k: pytest.fail("grading pool must not start"))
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
    assert calls == Counter({"openai/gsm8k": 1})
    assert hub_loads.loads[0][2]["revision"] == "a" * 40
    assert "revision" not in hub_loads.loads[1][2]


@needs_math_verify
def test_real_pool_turns_a_hanging_answer_into_a_counted_timeout(cfg, tmp_path, fake_vllm):
    """End to end with real math-verify in killable workers: the eval finishes, the hanging sample scores 0."""
    from critic_handoff.grading import GradingPool

    class HangingEngine(FakeEngine):
        def generate(self, prompts_, sampling_params, **kwargs):
            out = super().generate(prompts_, sampling_params, **kwargs)
            out[0].outputs[1].text = "\\boxed{9^{9^{9^{9}}}}"
            return out

    cfg["grading"].update(num_workers=2, timeout_s=3)
    with GradingPool(cfg) as pool:
        out = evaluation.eval_checkpoint(cfg, llm=HangingEngine(), grader=pool, output_dir=tmp_path)
    assert out["grading"]["timeouts"] == 2  # sample 1 of the one MATH-500 and the one GSM8K example
    assert out["results"]["math500"]["score"] == 0.25  # only sample 2 is right; the hanging one scored 0
    import json

    samples = json.loads(open(out["results_path"], encoding="utf-8").read())["examples"]["math500"][0]["samples"]
    assert samples[1]["failure_type"] == "timeout" and samples[1]["score"] == 0.0


# ------------------------------------------------------------------------------- code-eval sandboxing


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
