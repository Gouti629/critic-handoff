"""scripts/eval_report.py on small synthetic eval files: no network, no math-verify (a fake grader)."""

from __future__ import annotations

import hashlib
import json

import pytest

from conftest import load_script
from critic_handoff.config import load_config

report = load_script("eval_report")


class FakeGrader:
    """GradingPool.score stand-in: the box matches the reference answer exactly, after rule (b)'s normalization."""

    def __init__(self):
        self.calls = []

    def score(self, output, ground_truth, **kwargs):
        self.calls.append((output, ground_truth, kwargs))
        (content,) = report.boxes(output)
        ok = report.normalize_answer(content) == report.normalize_answer(
            report.reference_answer(ground_truth, kwargs.get("delimiter")))
        return (1.0 if ok else 0.0), {}

    def counts(self):
        return {"graded": len(self.calls), "timeouts": 0, "crashes": 0}


class Pool(FakeGrader):
    """grading.GradingPool stand-in for main(): built from the config, used as a context manager."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


def sample(output, score=0.0, truncated=False):
    return {"output": output, "score": score, "truncated": truncated}


def with_correct(prefix: str, counts, k: int = 4) -> list[dict]:
    """Eval examples <prefix>_<i> with counts[i] of their k samples graded correct."""
    return [{"example_id": f"{prefix}_{i}",
             "samples": [sample("\\boxed{1}", 1.0)] * c + [sample("\\boxed{0}")] * (k - c)}
            for i, c in enumerate(counts)]


LEVELED = {"math500": {f"math500_{i}": {"ground_truth": "1", "reference": "1", "level": lv}
                       for i, lv in enumerate([1, 1, 3, 3])}, "gsm8k": {}}


REFERENCES = {
    "math500": {"math500_0_aa": {"ground_truth": "\\frac{1}{2}", "reference": "\\frac{1}{2}", "level": 1},
                "math500_1_bb": {"ground_truth": "5", "reference": "5", "level": 3}},
    "gsm8k": {"gsm8k_0_cc": {"ground_truth": "She sells 1,200 eggs. #### 1,200", "reference": "1200", "level": None}},
}
EXAMPLES = {
    "math500": [
        {"example_id": "math500_0_aa", "samples": [
            sample("so \\boxed{\\frac{1}{2}}", 1.0),
            sample("first \\boxed{\\dfrac{1}{2}}, no: \\boxed{3}"),  # (a): the earlier box is right
            sample("The answer is $\\frac{1}{2}$."),  # (b): no box, the reference at the end
            sample("I ran out of tokens while", truncated=True)]},
        {"example_id": "math500_1_bb", "samples": [
            sample("\\boxed{5}", 1.0),
            sample("so the total is 15"),  # no (b): "5" only inside 15
            sample("the answer is 5 apples"),  # (b)
            sample("\\boxed{4} or maybe \\boxed{6}")]},  # two boxes, neither right
        {"example_id": "math500_2_zz", "samples": [  # not in the pinned dataset: graded scores only
            sample("\\boxed{9} and then \\boxed{8}"), *[sample("\\boxed{8}") for _ in range(3)]]},
    ],
    "gsm8k": [
        {"example_id": "gsm8k_0_cc", "samples": [
            sample("\\boxed{1,200}", 1.0),
            sample("so she sells 1,200 eggs."),  # (b), thousands separator normalized
            sample("\\boxed{1000}"),  # one wrong box: no rule
            sample("\\boxed{1200} hmm, \\boxed{1100}")]},  # (a), graded with GSM8K's delimiter
    ],
}


def test_boxes_and_the_approximate_string_rule():
    assert report.boxes("a \\boxed{1} b \\boxed{\\frac{1}{2}} c") == ["1", "\\frac{1}{2}"]
    assert report.boxes("\\boxed{\\boxed{5}}") == ["\\boxed{5}", "5"]  # the grader reads the last, inner one
    assert report.boxes("\\boxed{3} then \\boxed{4") == ["3", None] and report.boxes("none") == []
    assert report.strip_think("<think>\\boxed{1}</think> \\boxed{2}") == "\\boxed{2}"
    assert report.reference_answer("Reasoning... #### 1,000", "####") == "1000"
    assert report.normalize_answer("$\\left( 3, \\dfrac{\\pi}{2} \\right)$.") == "(3,\\frac{\\pi}{2})"
    tail = report.reference_in_tail
    assert tail("so x = 2.", "2") and not tail("so x = 12", "2") and not tail("x = 2.5", "2")
    assert not tail("x = 0.2", "2")
    assert tail("I think the answer is (3, \\frac{\\pi}{2})", "\\left(3,\\frac{\\pi}{2}\\right)")
    assert not tail("2" + "." * 400, "2")  # only the last 300 characters count
    assert not tail("anything", "")
    question, answer = "What is 1+1?", "2"
    digest = hashlib.md5(f"{question}||{answer}".encode()).hexdigest()[:12]
    assert report.example_id("math500", 7, question, answer) == f"math500_7_{digest}"  # eval-anything's ids


def test_eval_metrics_count_each_rule_rate_and_level():
    grader = FakeGrader()
    m = report.eval_metrics(EXAMPLES["math500"], REFERENCES["math500"], grader, {}, levels=True)
    assert (m["n_examples"], m["n_samples"], m["unmatched_examples"]) == (3, 12, 1)
    assert m["graded_accuracy"] == pytest.approx((0.25 + 0.25 + 0.0) / 3)
    assert m["lenient_accuracy"] == pytest.approx((0.75 + 0.5 + 0.0) / 3)
    assert (m["lenient_a"], m["lenient_b"]) == (1, 2)
    assert m["multi_box_rate"] == pytest.approx(3 / 12) and m["no_box_rate"] == pytest.approx(4 / 12)
    assert m["truncation_rate"] == pytest.approx(1 / 12)
    assert m["by_level"] == {"1": {"n_examples": 1, "graded_accuracy": 0.25, "lenient_accuracy": 0.75},
                             "3": {"n_examples": 1, "graded_accuracy": 0.25, "lenient_accuracy": 0.5}}
    # rule (a) graded only earlier boxes of wrong-marked samples of known examples
    assert sorted(c[0] for c in grader.calls) == ["\\boxed{4}", "\\boxed{\\dfrac{1}{2}}"]

    g = report.eval_metrics(EXAMPLES["gsm8k"], REFERENCES["gsm8k"], grader, {"delimiter": "####"})
    assert (g["graded_accuracy"], g["lenient_accuracy"], g["lenient_a"], g["lenient_b"]) == (0.25, 0.75, 1, 1)
    assert "by_level" not in g
    assert grader.calls[-1] == ("\\boxed{1200}", "She sells 1,200 eggs. #### 1,200", {"delimiter": "####"})


def _quick_eval(path, examples):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"results": {}, "examples": examples, "timestamp": "t"}), encoding="utf-8")
    return path


def _phase0(tmp_path, with_samples: bool):
    """A Phase 0 layout: summary_eval_step0.json + run_meta.json in data/phase0, samples under its run_dir."""
    data_dir, run0 = tmp_path / "data" / "phase0", tmp_path / "runs" / "phase0_2048"
    data_dir.mkdir(parents=True)
    summary = {"results_file": "eval_step0/quick_eval_2026-12-04_20-09-37.json",
               "evals": {"math500": {"score": 0.715, "n": 500, "truncation_rate": 0.0835},
                         "gsm8k": {"score": 0.8203, "n": 1319, "truncation_rate": 0.0004}}}
    (data_dir / "summary_eval_step0.json").write_text(json.dumps(summary), encoding="utf-8")
    (data_dir / "run_meta.json").write_text(json.dumps({"stages": {"eval": {"config": {"run_dir": str(run0)}}}}),
                                            encoding="utf-8")
    if with_samples:
        _quick_eval(run0 / summary["results_file"], EXAMPLES)
    return {"train": {"step0_eval": str(data_dir / "summary_eval_step0.json")}}


def test_step0_comes_from_phase0s_samples_or_else_its_summary_with_the_missing_metrics(tmp_path):
    path, note = report.step0_source(_phase0(tmp_path / "with", with_samples=True))
    assert path.name == "quick_eval_2026-12-04_20-09-37.json" and "samples from" in note
    path, note = report.step0_source(_phase0(tmp_path / "without", with_samples=False))
    assert path.name == "summary_eval_step0.json" and "only the summary" in note

    rep = report.build_report({0: path}, REFERENCES, FakeGrader(), {})
    step0 = rep["steps"]["0"]
    assert step0["missing"] == list(report.NOT_IN_SUMMARY) and step0["evals"]["math500"]["graded_accuracy"] == 0.715
    assert step0["evals"]["gsm8k"]["truncation_rate"] == 0.0004
    md = report.markdown(rep)
    assert "| 0 | 0.715 | n/a |" in md and "missing multi_box_rate, no_box_rate, lenient_accuracy" in md


def test_main_writes_report_json_and_a_markdown_table(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "phaseA" / "van-s0"
    _quick_eval(run / "eval" / "step_0025" / "quick_eval_2026-12-05_21-00-00.json", {"math500": [], "gsm8k": []})
    _quick_eval(run / "eval" / "step_0025" / "quick_eval_2026-12-05_22-00-00.json", EXAMPLES)  # the newest wins
    _quick_eval(run / "eval" / "step_0050" / "quick_eval_2026-12-05_23-00-00.json", EXAMPLES)
    assert sorted(report.step_files(run)) == [25, 50] and report.step_files(run)[25].name.endswith("22-00-00.json")
    step0 = _quick_eval(tmp_path / "phase0" / "quick_eval_step0.json", {"math500": EXAMPLES["math500"]})
    monkeypatch.setattr(report, "load_references", lambda cfg: (REFERENCES, {"gsm8k": {"delimiter": "####"}}))

    class Pool(FakeGrader):
        def __init__(self, cfg):
            super().__init__()
            assert cfg["grading"]["timeout_s"] == load_config("configs/phaseA.yaml")["grading"]["timeout_s"]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr(report.grading, "GradingPool", Pool)
    out = tmp_path / "out"
    assert report.main(["--run_dir", str(run), "--step0", str(step0), "--out", str(out)]) == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert sorted(rep["steps"], key=int) == ["0", "25", "50"] and "gsm8k" not in rep["steps"]["0"]["evals"]
    assert rep["steps"]["25"]["evals"]["gsm8k"]["lenient_a"] == 1 and rep["lenient_rules"]["b"].startswith(
        "approximate string rule")
    assert rep["grading"]["graded"] > 0 and rep["grader_id"]
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "## math500" in md and "| 25 | 0.167 | 0.417 | 1 | 2 | 0.250 | 0.333 | 0.083 |" in md
    assert "## MATH-500 accuracy by level (graded / lenient)" in md and "| 50 | 0.250 / 0.750 | 0.250 / 0.500 |" in md
    assert "approximate string rule" in md


def test_paired_change_by_hand_and_its_refusals():
    base, row = with_correct("math500", [4, 2, 0, 1]), with_correct("math500", [4, 4, 1, 0])
    out = report.paired_change(base, row, LEVELED["math500"], levels=True, replicates=2000, seed=0)
    # per-problem mean@4 changes 0, +0.5, +0.25, -0.25
    assert out["mean_change"] == pytest.approx(0.125) and (out["n_problems"], out["k"]) == (4, 4)
    assert (out["gained_ge2"], out["lost_ge2"]) == (1, 0)  # 2 -> 4 gained two; 1 -> 0 lost only one
    low, high = out["ci"]
    assert -0.25 <= low < 0.125 < high <= 0.5
    assert out["by_level"]["1"]["mean_change"] == pytest.approx(0.25) and out["by_level"]["1"]["n_problems"] == 2
    assert out["by_level"]["3"]["mean_change"] == pytest.approx(0.0)
    up = report.paired_change(with_correct("g", [0, 0, 2]), with_correct("g", [1, 1, 3]), {}, levels=False,
                              replicates=500, seed=0)
    assert (up["mean_change"], up["ci"], "by_level" in up) == (0.25, [0.25, 0.25], False)  # every problem +1 of 4
    mixed = report.paired_change(with_correct("g", [1, 3]), with_correct("g", [3, 0]), {}, levels=False,
                                 replicates=500, seed=0)
    assert (mixed["mean_change"], mixed["gained_ge2"], mixed["lost_ge2"]) == (-0.125, 1, 1)
    with pytest.raises(ValueError, match="cover different problems: 1 only in the baseline"):
        report.paired_change(base, row[:3], {}, levels=False, replicates=10, seed=0)
    with pytest.raises(ValueError, match="different numbers of samples"):
        report.paired_change(base, with_correct("math500", [4, 4, 1, 0], k=8), {}, levels=False, replicates=10,
                             seed=0)


def test_main_pairs_every_row_with_the_baseline_including_extra_files(tmp_path, monkeypatch, caplog):
    run = tmp_path / "runs" / "phaseA" / "van-s0"
    base = {"math500": with_correct("math500", [4, 2, 0, 1]), "gsm8k": with_correct("gsm8k", [1, 3])}
    later = {"math500": with_correct("math500", [4, 4, 1, 0]), "gsm8k": with_correct("gsm8k", [3, 0])}
    _quick_eval(run / "eval" / "step_0025" / "quick_eval_2026-12-05_22-00-00.json", later)
    step0 = _quick_eval(tmp_path / "phase0" / "quick_eval_step0.json", base)
    rerun = run / "eval" / "step_0000_a100"  # not a step_<n> folder: only --extra brings it in
    _quick_eval(rerun / "quick_eval_2026-12-06_09-00-00.json", later)
    _quick_eval(rerun / "quick_eval_2026-12-06_10-00-00.json", base)  # the newest match of the glob
    monkeypatch.setattr(report, "load_references", lambda cfg: (LEVELED, {}))
    monkeypatch.setattr(report.grading, "GradingPool", Pool)
    out = tmp_path / "out"
    args = ["--run_dir", str(run), "--step0", str(step0), "--out", str(out), "--replicates", "2000",
            "--extra", f"step0_a100={rerun.as_posix()}/quick_eval_*.json"]
    assert report.main(args) == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert list(rep["steps"]) == ["0", "25", "step0_a100"]
    assert rep["steps"]["step0_a100"]["source"].endswith("10-00-00.json")
    paired = rep["paired"]
    assert (paired["baseline"], paired["replicates"], paired["seed"]) == ("0", 2000, 0)
    m, g = paired["rows"]["25"]["math500"], paired["rows"]["25"]["gsm8k"]
    assert m["mean_change"] == pytest.approx(0.125) and (m["gained_ge2"], m["lost_ge2"]) == (1, 0)
    assert set(m["by_level"]) == {"1", "3"} and "by_level" not in g
    assert g["mean_change"] == pytest.approx(-0.125) and (g["gained_ge2"], g["lost_ge2"]) == (1, 1)
    assert paired["rows"]["step0_a100"]["math500"]["ci"] == [0.0, 0.0]  # the same samples as the baseline
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "## Paired change in mean@k vs 0" in md and "| 25 | +0.125 [" in md
    assert "| step0_a100 | +0.000 [0.000, 0.000] | 0 | 0 | 4 |" in md and "| row | level 1 | level 3 |" in md

    assert report.main([*args, "--baseline", "step0_a100"]) == 0
    paired = json.loads((out / "report.json").read_text(encoding="utf-8"))["paired"]
    assert paired["baseline"] == "step0_a100" and set(paired["rows"]) == {"0", "25"}
    with pytest.raises(SystemExit):
        report.main([*args, "--baseline", "step_9"])  # not a row
    _quick_eval(run / "eval" / "step_0050" / "quick_eval_2026-12-05_23-00-00.json",
                {"math500": later["math500"][:3], "gsm8k": later["gsm8k"]})
    caplog.clear()
    assert report.main(args) == 2 and "cover different problems" in caplog.text  # refused, not misreported
