"""scripts/phase0.py end to end with a fake vLLM engine, fake grader and the tiny Qwen3 (CPU, no network)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import types
from types import SimpleNamespace

import pytest

from conftest import StubChatTokenizer, load_script
from critic_handoff import data, grading, prompts, runmeta
from critic_handoff.config import derive_seed

pq = pytest.importorskip("pyarrow.parquet")
phase0 = load_script("phase0")


# ------------------------------------------------------------------------------------------- fakes


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeEngine:
    """Answers question Q<i> correctly in (i % (n+1)) of n student samples and always with the reference.

    Sample 0 of every prompt hits max_new_tokens (finish_reason "length") after its \\boxed{}: correct for the
    teacher and for every student prompt with i % (n+1) >= 1, which exercises the truncation rule.
    """

    def __init__(self, fail_on_call=None):
        self.tokenizer = StubChatTokenizer()
        self.calls = []
        self.fail_on_call = fail_on_call

    def get_tokenizer(self):
        return self.tokenizer

    def generate(self, inputs, sampling, **kwargs):
        self.calls.append(sampling)
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("simulated crash")
        outputs = []
        for inp, sp in zip(inputs, sampling):
            text = "".join(chr(t) for t in inp["prompt_token_ids"])
            i = int(re.search(r"Q(\d+)", text).group(1))
            teacher = "reference solution" in text
            completions = []
            for j in range(sp.n):
                correct = teacher or j < i % (sp.n + 1)
                out = f"work \\boxed{{{i if correct else -1}}}"
                completions.append(SimpleNamespace(index=j, text=out, token_ids=[ord(c) for c in out][:6],
                                                   finish_reason="length" if j == 0 else "stop"))
            outputs.append(SimpleNamespace(outputs=completions))
        return outputs


class FakeGradingPool:
    """Stands in for grading.GradingPool: compares the last box; texts in ``hang_texts`` 'time out' (score 0)."""

    hang_texts: set = set()
    instances: list = []

    def __init__(self, cfg=None, **kwargs):
        self.grade_calls = 0
        self._counts = {"graded": 0, "timeouts": 0, "crashes": 0}
        FakeGradingPool.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def grade_many(self, completions, answers, detail=False):
        self.grade_calls += 1
        out = []
        for completion, answer in zip(completions, answers):
            self._counts["graded"] += 1
            if completion in self.hang_texts:
                self._counts["timeouts"] += 1
                out.append((0, "timeout"))
            else:
                out.append((int(data.last_boxed(completion) == str(answer)), "ok"))
        return out if detail else [score for score, _ in out]

    def counts(self):
        return dict(self._counts)


def make_pool(n=7, long_solution_for=None):
    pool = []
    for i in range(n):
        solution = f"Reasoning {i}. \\boxed{{{i}}}"
        if i == long_solution_for:
            solution = "x" * 5000 + solution
        pool.append({"id": f"{'gsm8k' if i % 2 else 'math'}-train-{i}", "source": "gsm8k" if i % 2 else "math",
                     "level": None if i % 2 else 4, "question": f"Q{i}: what is {i}?", "solution": solution,
                     "answer": str(i)})
    return pool


@pytest.fixture
def env(cfg, tmp_path, monkeypatch):
    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setattr(grading, "GradingPool", FakeGradingPool)
    monkeypatch.setattr(FakeGradingPool, "hang_texts", set())
    monkeypatch.setattr(FakeGradingPool, "instances", [])
    cfg["teacher_check"]["num_prompts"] = 5
    cfg["filter"]["shard_size"] = 3
    pool = make_pool()
    monkeypatch.setattr(data, "load_train_pool", lambda c: (list(pool), {"n_prompts": len(pool), "fingerprint": "f"}))
    args = argparse.Namespace(hf_repo=None, with_code_evals=False, sandbox=None, ignore_gates=False)
    ctx = phase0.Ctx(cfg=cfg, config_path="configs/phase0.yaml", overrides=[], run_dir=tmp_path, args=args)
    return SimpleNamespace(ctx=ctx, pool=pool, monkeypatch=monkeypatch)


def use_engine(env, engine):
    from critic_handoff import rollout

    env.monkeypatch.setattr(rollout, "make_llm", lambda cfg, enable_lora=False: engine)
    return engine


# ---------------------------------------------------------------------------------------- teacher


def test_teacher_stage(env):
    env.pool[:] = make_pool(n=6, long_solution_for=3)
    env.ctx.cfg["teacher_check"]["num_prompts"] = 6  # needs every candidate, so the long one is reached
    engine = use_engine(env, FakeEngine())
    timing = phase0.stage_teacher(env.ctx)
    rows = pq.read_table(env.ctx.run_dir / phase0.TEACHER_CHECK).to_pylist()
    assert len(rows) == 5
    assert "gsm8k-train-3" not in {r["prompt_id"] for r in rows}  # teacher prompt too long for the budget
    summary = json.loads((env.ctx.run_dir / phase0.SUMMARY_TEACHER).read_text(encoding="utf-8"))
    assert summary["skipped_long_teacher_prompts"] == ["gsm8k-train-3"]
    row = rows[0]
    i = int(row["answer"])
    assert row["teacher_pass"] == 1.0
    assert row["student_pass"] == pytest.approx((i % 9) / 8)
    assert row["rollout_token_ids"] == [ord(c) for c in row["student_texts"][0]][:6]
    assert row["rollout_reward"] == row["student_rewards"][0]
    prompts.check_thinking_off("".join(chr(t) for t in row["student_prompt_ids"]))
    assert row["student_trunc"] == pytest.approx(1 / 8)
    # truncation rule: the truncated sample still scores 1 when it boxed the right answer, and is tracked
    assert row["student_rewards"][0] == int(i % 9 >= 1) and row["student_finish_reasons"][0] == "length"
    assert row["student_trunc_correct"] == pytest.approx((i % 9 >= 1) / 8)
    assert row["teacher_trunc_correct"] == pytest.approx(1 / 8)
    all_stats = summary["by_source"]["all"]
    assert all_stats["teacher_trunc_correct"] == pytest.approx(1 / 8)
    assert all_stats["teacher_pass"] == 1.0
    assert all_stats["gap_points"] == pytest.approx(100 * (1 - all_stats["student_pass"]))
    assert summary["gates"]["pass_gap_points"]["passed"] is (all_stats["gap_points"] >= 10)
    # per-prompt seeds derive from the prompt id, per stream
    student_seeds = [sp.seed for sp in engine.calls[0]]
    assert student_seeds == [derive_seed(0, "teacher_check", "student", r["prompt_id"]) for r in rows]
    assert timing["new_tokens"] == sum(sum(r["student_num_tokens"]) + sum(r["teacher_num_tokens"]) for r in rows)
    # one grading pool graded both the student and the teacher samples; its counts land in the summary
    assert len(FakeGradingPool.instances) == 1 and FakeGradingPool.instances[0].grade_calls == 2
    assert summary["grading_timeouts"] == {"graded": 5 * 8 * 2, "timeouts": 0, "crashes": 0}
    assert row["student_grade_status"] == ["ok"] * 8 and row["teacher_grade_status"] == ["ok"] * 8


def test_summarize_teacher_gate():
    trunc = {"student_trunc_correct": 0.0, "teacher_trunc_correct": 0.0}
    rows = [{"source": "gsm8k", "student_pass": 0.5, "teacher_pass": 0.75, "student_trunc": 0.0, "teacher_trunc": 0.0,
             "student_num_tokens": [10], "teacher_num_tokens": [12], **trunc},
            {"source": "math", "student_pass": 0.25, "teacher_pass": 0.25, "student_trunc": 0.5,
             "teacher_trunc": 0.0, "student_num_tokens": [30], "teacher_num_tokens": [20], **trunc}]
    s = phase0.summarize_teacher(rows, {"min_pass_gap_points": 10.0})
    assert s["by_source"]["gsm8k"]["gap_points"] == pytest.approx(25.0)
    assert s["by_source"]["math"]["gap_points"] == pytest.approx(0.0)
    assert s["by_source"]["all"]["gap_points"] == pytest.approx(12.5)
    assert s["passed"] is True
    assert phase0.summarize_teacher(rows, {"min_pass_gap_points": 20.0})["passed"] is False


# --------------------------------------------------------------------------------------------- kl


class PieceTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(" \\boxed{" if i == 50 else ("}" if i == 51 else "a") for i in ids)


def test_kl_stage_on_tiny_model(env, tiny_qwen3):
    import pyarrow as pa
    import transformers

    from critic_handoff import scoring

    rows = []
    for i in range(6):
        completion = [10 + i, 11, 50, 7, 51, 1] if i % 2 == 0 else [12, 13, 14 + i]
        rows.append({"prompt_id": f"p{i}", "source": "gsm8k" if i % 2 else "math",
                     "student_prompt_ids": [3, 4, 5 + i], "teacher_prompt_ids": [3, 4, 30, 31, 32, 5 + i],
                     "rollout_token_ids": completion, "rollout_reward": i % 2,
                     "rollout_finish_reason": "length" if i in (1, 2) else "stop"})
    table = pa.Table.from_pylist(rows, schema=pa.schema([
        ("prompt_id", pa.string()), ("source", pa.string()), ("student_prompt_ids", pa.list_(pa.int32())),
        ("teacher_prompt_ids", pa.list_(pa.int32())), ("rollout_token_ids", pa.list_(pa.int32())),
        ("rollout_reward", pa.int8()), ("rollout_finish_reason", pa.string())]))
    pq.write_table(table, env.ctx.run_dir / phase0.TEACHER_CHECK)
    env.monkeypatch.setattr(scoring, "load_model", lambda cfg, device: tiny_qwen3)
    env.monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: PieceTokenizer())
    env.monkeypatch.setattr(prompts, "check_thinking_off", lambda text: None)
    env.ctx.cfg["kl"].update(max_tokens_per_batch=30, max_batch_size=2, chunk_size=2)

    timing = phase0.stage_kl(env.ctx)
    tokens = pq.read_table(env.ctx.run_dir / phase0.KL_TOKENS).to_pylist()
    assert len(tokens) == sum(len(r["rollout_token_ids"]) for r in rows) == timing["scored_tokens"]
    p0 = [t for t in tokens if t["prompt_id"] == "p0"]
    assert [t["is_answer"] for t in p0] == [False, False, True, True, True, True]
    assert [t["token_id"] for t in p0] == rows[0]["rollout_token_ids"]
    assert all(t["D"] > 0 for t in tokens)

    # the stage's numbers match a direct computation for one rollout
    import torch
    with torch.no_grad():
        s, mask = scoring.completion_logits(tiny_qwen3, [rows[1]["student_prompt_ids"]], [rows[1]["rollout_token_ids"]])
        t, _ = scoring.completion_logits(tiny_qwen3, [rows[1]["teacher_prompt_ids"]], [rows[1]["rollout_token_ids"]])
        D, _ = scoring.per_token_fkl(s, t, mask)
    p1 = [x["D"] for x in tokens if x["prompt_id"] == "p1"]
    assert p1 == pytest.approx(D[0].tolist(), rel=1e-3, abs=1e-5)

    summary = json.loads((env.ctx.run_dir / phase0.SUMMARY_KL).read_text(encoding="utf-8"))
    assert summary["n_rollouts"] == 6 and summary["rollouts_without_boxed"] == 3
    assert (summary["truncated_rollouts"], summary["truncated_correct_rollouts"]) == (2, 1)  # p1 (reward 1), p2
    assert 0 < summary["answer_share_of_D"] < 1
    assert set(summary["gates"]) == {"mean_token_kl", "answer_kl_share"}


def test_summarize_kl_statistics():
    rollouts = [
        {"prompt_id": "a", "source": "math", "reward": 1, "D": [0.1, 0.1, 2.0], "r": [0.0, 0.1, 0.2],
         "answer": [False, False, True]},
        {"prompt_id": "b", "source": "gsm8k", "reward": 0, "D": [0.2, 0.2], "r": [0.1, 0.1],
         "answer": [False, False]},
    ]
    s = phase0.summarize_kl(rollouts, {"min_mean_token_kl": 0.01, "max_answer_kl_share": 0.5})
    assert s["n_tokens"] == 5
    assert s["token_mean_D"] == pytest.approx(2.6 / 5)
    assert s["answer_share_of_D"] == pytest.approx(2.0 / 2.6)
    assert s["top1pct_share_of_D"] == pytest.approx(2.0 / 2.6)  # top-1% of 5 tokens = 1 token
    assert s["mean_D_correct"] == pytest.approx(2.2 / 3) and s["mean_D_wrong"] == pytest.approx(0.2)
    assert s["gates"]["mean_token_kl"]["passed"] is True
    assert s["gates"]["answer_kl_share"]["passed"] is False and s["passed"] is False


def test_token_budget_batches():
    lengths = [(10, 5), (3, 2), (30, 30), (8, 8), (4, 1)]
    batches = phase0.token_budget_batches(lengths, max_tokens=40, max_batch=2)
    assert sorted(i for b in batches for i in b) == list(range(5))
    for b in batches:
        assert len(b) <= 2
        if len(b) > 1:
            assert len(b) * (max(lengths[i][0] for i in b) + max(lengths[i][1] for i in b)) <= 40
    assert [2] in batches  # an item over budget gets its own batch


# ----------------------------------------------------------------------------------------- filter


def test_filter_shards_resume_after_crash_and_reconcile(env):
    run_dir = env.ctx.run_dir
    use_engine(env, FakeEngine(fail_on_call=2))
    with pytest.raises(RuntimeError, match="simulated crash"):
        phase0.stage_filter(env.ctx)
    assert sorted(p.name for p in (run_dir / phase0.ROLLOUT_DIR).iterdir()) == ["shard_000.parquet"]
    assert len(data.read_pass_rates(run_dir / phase0.PASS_RATES)) == 3

    engine = use_engine(env, FakeEngine())
    FakeGradingPool.instances.clear()
    timing = phase0.stage_filter(env.ctx)
    assert timing["prompts_done_before"] == 3 and timing["prompts_sampled"] == 4
    assert sum(len(c) for c in engine.calls) == 4
    # one long-lived grading pool served every shard of the run
    assert len(FakeGradingPool.instances) == 1 and FakeGradingPool.instances[0].grade_calls == 2
    shards = sorted(p.name for p in (run_dir / phase0.ROLLOUT_DIR).iterdir())
    assert shards == ["shard_000.parquet", "shard_001.parquet", "shard_002.parquet"]
    records = data.read_pass_rates(run_dir / phase0.PASS_RATES)
    assert sorted(records) == sorted(ex["id"] for ex in env.pool)
    for ex in env.pool:
        i = int(ex["answer"])
        rec = records[ex["id"]]
        # sample 0 is truncated; it is correct (and counted in k) whenever i % 9 >= 1
        assert rec["k"] == i % 9 and rec["n_truncated"] == 1 and rec["n_truncated_correct"] == int(i % 9 >= 1)
    rollouts = pq.read_table(run_dir / phase0.ROLLOUT_DIR / "shard_001.parquet").to_pylist()
    assert set(rollouts[0]) == {"prompt_id", "sample_idx", "completion_token_ids", "text", "reward",
                                "finish_reason", "num_tokens", "grade_status"}
    assert len(rollouts) == 3 * 8 and {r["grade_status"] for r in rollouts} == {"ok"}

    summary = json.loads((run_dir / phase0.SUMMARY_FILTER).read_text(encoding="utf-8"))
    assert summary["n_prompts"] == 7
    assert sum(summary["p_hat_histogram"].values()) == 7 and len(summary["p_hat_histogram"]) == 9
    assert summary["p_hat_0"] == 1  # Q0
    assert summary["kept"]["total"] == 6 and summary["zero_sample"]["total"] == 1
    assert summary["recommended_layout"]["layout"] == "32x4"
    assert summary["truncation_rate"] == pytest.approx(1 / 8)
    assert summary["truncated_correct_rate"] == pytest.approx(6 / 56)  # Q1..Q6: one truncated-but-correct each
    assert summary["grading_timeouts"] == {"graded": 56, "timeouts": 0, "crashes": 0}

    # crash between the parquet write and the pass_rates append: the records are rebuilt from the shard
    lines = (run_dir / phase0.PASS_RATES).read_text(encoding="utf-8").splitlines()
    (run_dir / phase0.PASS_RATES).write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    engine = use_engine(env, FakeEngine())
    timing = phase0.stage_filter(env.ctx)
    assert timing["recovered_from_shards"] == 1 and engine.calls == []
    assert data.read_pass_rates(run_dir / phase0.PASS_RATES) == records


def test_grading_timeouts_flow_into_records_shards_and_summary(env):
    """Samples whose grading timed out score 0 and are counted per prompt, per sample and in the summary,
    including when pass rates are rebuilt from a shard after a crash."""
    run_dir = env.ctx.run_dir
    FakeGradingPool.hang_texts = {"work \\boxed{-1}"}  # every wrong answer 'hangs' (so k is unchanged)
    use_engine(env, FakeEngine())
    phase0.stage_filter(env.ctx)
    records = data.read_pass_rates(run_dir / phase0.PASS_RATES)
    for ex in env.pool:
        i = int(ex["answer"])
        assert records[ex["id"]]["k"] == i % 9
        assert records[ex["id"]]["n_grading_timeouts"] == 8 - i % 9
    statuses = [r["grade_status"] for p in sorted((run_dir / phase0.ROLLOUT_DIR).iterdir())
                for r in pq.read_table(p).to_pylist()]
    assert statuses.count("timeout") == sum(8 - i for i in range(7)) == 35
    summary = json.loads((run_dir / phase0.SUMMARY_FILTER).read_text(encoding="utf-8"))
    assert summary["grading_timeouts"] == {"graded": 56, "timeouts": 35, "crashes": 0}

    lines = (run_dir / phase0.PASS_RATES).read_text(encoding="utf-8").splitlines()
    (run_dir / phase0.PASS_RATES).write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    phase0.stage_filter(env.ctx)  # reconcile rebuilds the last record, timeouts included
    assert data.read_pass_rates(run_dir / phase0.PASS_RATES) == records


def test_next_shard_index(tmp_path):
    assert phase0.next_shard_index(tmp_path) == 0
    (tmp_path / "shard_000.parquet").touch()
    (tmp_path / "shard_007.parquet").touch()
    (tmp_path / "shard_008.parquet.tmp").touch()
    assert phase0.next_shard_index(tmp_path) == 8


# ------------------------------------------------------------------------------------- eval, runner


def test_eval_stage_writes_summary(env):
    from critic_handoff import evaluation

    calls = []
    results_file = env.ctx.run_dir / phase0.EVAL_DIR / "quick_eval_x.json"

    grading_info = {"scorer_calls": 2000, "timeouts": 1, "crashes": 0,
                    "by_eval": {"math500": {"scorer_calls": 2000, "timeouts": 1, "crashes": 0}}}

    def fake_eval_checkpoint(cfg, adapter_path=None, **kwargs):
        calls.append(("eval", adapter_path, kwargs))
        return {"results": {}, "results_path": str(results_file), "wall_seconds": 3.0, "grading": grading_info,
                "summary": {"math500": {"metric": "mean@4", "score": 0.6, "n": 500, "generated_tokens": 1000,
                                        "generation_seconds": 4.0}}}

    env.monkeypatch.setattr(evaluation, "eval_checkpoint", fake_eval_checkpoint)
    env.monkeypatch.setattr(evaluation, "ensure_code_sandbox", lambda mode: calls.append(("sandbox", mode)) or "bwrap")
    env.ctx.args.with_code_evals = True
    timing = phase0.stage_eval(env.ctx)
    assert [c[0] for c in calls] == ["sandbox", "eval"]  # sandbox checked before the model is loaded
    assert calls[1][1] is None and calls[1][2]["limit"] is None
    assert [c["name"] for c in calls[1][2]["eval_configs"]] == ["math500", "gsm8k", "mbpp"]
    summary = json.loads((env.ctx.run_dir / phase0.SUMMARY_EVAL).read_text(encoding="utf-8"))
    assert summary["step"] == 0 and summary["adapter"] is None and summary["code_sandbox"] == "bwrap"
    assert summary["model_revision"] == env.ctx.cfg["model"]["revision"]
    assert summary["grading_timeouts"] == grading_info
    assert summary["results_file"].replace("\\", "/") == "eval_step0/quick_eval_x.json"
    assert timing["new_tokens_per_s"] == 250.0


def test_run_stage_records_meta_and_timing(env):
    env.monkeypatch.setitem(phase0.STAGE_FUNCS, "teacher", lambda ctx: {"new_tokens": 10, "new_tokens_per_s": 5.0})
    assert phase0.run_stage(env.ctx, "teacher") == 0
    meta = runmeta.read_run_meta(env.ctx.run_dir)["stages"]["teacher"]
    assert meta["status"] == "done"
    assert meta["prompt_version"] == prompts.PROMPT_VERSION and meta["grader_id"] == grading.grader_id()
    assert meta["config"]["sampling"]["seed"] == 0 and meta["platform"]["backend"] in {"cpu", "cuda", "rocm"}
    timing = runmeta.read_json(env.ctx.run_dir / "timing.json")["teacher"]
    assert timing["new_tokens_per_s"] == 5.0 and "wall_seconds" in timing

    def broken(ctx):
        raise ValueError("boom")

    env.monkeypatch.setitem(phase0.STAGE_FUNCS, "kl", broken)
    with pytest.raises(ValueError):
        phase0.run_stage(env.ctx, "kl")
    meta = runmeta.read_run_meta(env.ctx.run_dir)["stages"]["kl"]
    assert meta["status"] == "failed" and "boom" in meta["error"]


def test_all_stops_after_kl_when_a_gate_fails(env):
    called = []

    def fake_call(cmd):
        stage = cmd[2]
        called.append(cmd)
        if stage == "kl":
            runmeta.atomic_write_json(env.ctx.run_dir / phase0.SUMMARY_TEACHER,
                                      {"gates": {"pass_gap_points": {"value": 4.0, "threshold": 10.0, "op": ">=",
                                                                     "passed": False}}})
            runmeta.atomic_write_json(env.ctx.run_dir / phase0.SUMMARY_KL,
                                      {"gates": {"mean_token_kl": {"value": 0.2, "threshold": 0.01, "op": ">=",
                                                                   "passed": True}}})
        return 0

    env.monkeypatch.setattr(phase0.subprocess, "call", fake_call)
    env.ctx.overrides = ["limit=20"]
    env.ctx.args.hf_repo = "me/runs"
    assert phase0.stage_all(env.ctx) == 3
    assert [c[2] for c in called] == ["teacher", "kl"]
    assert "limit=20" in called[0] and called[0][called[0].index("--hf_repo") + 1] == "me/runs"

    called.clear()
    env.ctx.args.ignore_gates = True
    assert phase0.stage_all(env.ctx) == 0
    assert [c[2] for c in called] == ["teacher", "kl", "eval", "filter"]
    assert phase0.gate_failures(env.ctx.run_dir) == ["pass_gap_points: 4.0 (needs >= 10.0)"]
