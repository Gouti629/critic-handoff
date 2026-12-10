"""train_opsd end to end on CPU: fake vLLM engine, fake grader and a tiny Qwen3 + PEFT (no GPU, no network)."""

from __future__ import annotations

import copy
import dataclasses
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pq = pytest.importorskip("pyarrow.parquet")

from conftest import (  # noqa: E402
    DIRTY,
    EOS,
    FakeEngine,
    FakeGradingPool,
    StubChatTokenizer,
    install_fake_vllm,
    load_script,
    make_tiny_qwen3,
)
from critic_handoff import (  # noqa: E402
    checkpoint,
    data,
    evaluation,
    grading,
    losses,
    rollout,
    runmeta,
    scoring,
    train_opsd,
)
from critic_handoff.config import ConfigError, derive_seed, resolve_path, revisions  # noqa: E402
from critic_handoff.train_opsd import read_rows  # noqa: E402


def make_pool(n=6):
    return [{"id": f"gsm8k-train-{i}" if i % 2 else f"math-train-algebra-{i}", "source": "gsm8k" if i % 2 else "math",
             "level": None if i % 2 else 4, "question": f"Q{i}: what is {i}?",
             "solution": f"Reasoning {i}. \\boxed{{{i}}}", "answer": str(i)} for i in range(n)]


@pytest.fixture
def env(phase_a_cfg, tmp_path, monkeypatch, git_checkout):
    """A tiny Phase A config with fake vLLM, grader, pool and model, and a clean git checkout under test."""
    install_fake_vllm(monkeypatch)
    monkeypatch.setattr(grading, "GradingPool", FakeGradingPool)
    monkeypatch.setattr(FakeGradingPool, "instances", [])
    pool = make_pool()
    monkeypatch.setattr(data, "load_train_pool",
                        lambda cfg: (list(pool), {"n_prompts": len(pool), "fingerprint": "tp"}))
    monkeypatch.setattr(scoring, "load_model",
                        lambda cfg, device: make_tiny_qwen3(vocab_size=256, max_position_embeddings=1024))
    engines = []

    def make_llm(cfg, enable_lora=False):
        assert enable_lora
        engines.append(FakeEngine())
        return engines[-1]

    monkeypatch.setattr(rollout, "make_llm", make_llm)
    eval_calls = []

    def fake_eval_checkpoint(cfg, adapter_path=None, **kwargs):
        assert (Path(adapter_path) / "adapter_model.safetensors").is_file()
        eval_calls.append({"adapter_path": Path(adapter_path), **kwargs})
        return {"results_path": None, "wall_seconds": 1.5, "dataset_revisions": {},
                "grading": {"scorer_calls": 8, "timeouts": 0, "crashes": 0},
                "summary": {"math500": {"metric": "mean@4", "score": 0.5, "n": 2, "finished_accuracy": 0.6}}}

    monkeypatch.setattr(evaluation, "eval_checkpoint", fake_eval_checkpoint)

    cfg = phase_a_cfg
    files = tmp_path / "data"
    files.mkdir()
    (files / "pool.jsonl").write_text("".join(json.dumps({"id": ex["id"], "source": ex["source"], "level": ex["level"],
                                                          "p_hat": 0.5}) + "\n" for ex in pool), encoding="utf-8")
    # promote_phase0.py's format: id strings, except critic_heldout, which holds {id, source, level, p_hat} records
    (files / "heldout.json").write_text(json.dumps({"math500": ["math500-0"], "gsm8k_test": ["gsm8k-test-0"],
                                                    "critic_heldout": [{"id": "gsm8k-train-99", "source": "gsm8k",
                                                                        "level": None, "p_hat": 0.375}],
                                                    "revisions": revisions(cfg)}), encoding="utf-8")
    (files / "step0.json").write_text(json.dumps({
        "step": 0, "adapter": None, "model": cfg["model"]["name"], "model_revision": cfg["model"]["revision"],
        "sampling": dict(cfg["sampling"]), "samples_per_prompt": cfg["eval"]["samples_per_prompt"], "limit": None,
        "wall_seconds": 9.0, "dataset_revisions": {"HuggingFaceH4/MATH-500": cfg["data"]["math500"]["revision"]},
        "grading_timeouts": {"scorer_calls": 1}, "evals": {"math500": {"metric": "mean@4", "score": 0.4, "n": 1}},
    }), encoding="utf-8")
    cfg["run_dir"] = str(tmp_path / "run")
    cfg["filter"]["sequences_per_step"] = 4
    cfg["lora"].update(r=4, alpha=8)
    cfg["train"].update(steps=3, prompts_per_step=2, rollouts_per_prompt=2, lr=1.0e-3, warmup_steps=2,
                        micro_batch_tokens=700, chunk_size=4, checkpoint_every=2, fork_step=2, eval_steps=[2, 3],
                        probe_every=2, probe_rollouts=2, probe_flat_step=2, top_tokens=5, top_tokens_context=3,
                        pool_file=str(files / "pool.jsonl"), heldout_file=str(files / "heldout.json"),
                        step0_eval=str(files / "step0.json"), exclude_ids=[],  # phaseA.yaml's id is not in this pool
                        sampler_gap_stop=None,  # the fake engine's log-probs are not the tiny model's (gap ~5 nats)
                        probe_file=None)  # tests that use the shared probe build their own
    return SimpleNamespace(cfg=cfg, run_dir=tmp_path / "run", tmp_path=tmp_path, engines=engines,
                           eval_calls=eval_calls, pool=pool, files=files, monkeypatch=monkeypatch, git=git_checkout)


def _parquet(run_dir, s):
    return pq.read_table(run_dir / "rollouts" / f"step_{s:04d}.parquet")


def _adapter_tensors(path):
    from safetensors.torch import load_file

    return load_file(str(Path(path) / "adapter_model.safetensors"))


# ------------------------------------------------------------------------------------------- the loop


def test_three_steps_write_every_output(env):
    totals = train_opsd.train(env.cfg)
    run, engine = env.run_dir, env.engines[0]
    assert totals["steps"] == 3

    rows = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in rows] == [1, 2, 3] and [r["rollout_step"] for r in rows] == [0, 1, 2]
    first = rows[0]
    for key in ("lr", "loss", "token_mean_D", "D_p50", "D_p90", "D_p99", "D_max", "top1pct_share_of_D",
                "answer_share_of_D", "mean_r", "sq_w_max", "sq_eff_token_frac", "grad_norm_preclip", "clipped",
                "reward_mean", "truncation_rate", "finished_accuracy", "mean_completion_len", "sampler_gap",
                "sampler_gap_signed", "new_tokens_per_s", "peak_gpu_mem_gb", "n_micro_batches", "probe_D",
                "kl_to_base", "adapter_id"):
        assert key in first, key
    assert set(first["timings"]) == set(train_opsd.TIMING_KEYS)
    assert (first["arm"], first["seed"]) == ("van", 0)
    assert [r["lr"] for r in rows] == pytest.approx([0.5e-3, 1e-3, 1e-3])  # warmup over 2 updates, then constant
    assert first["loss"] == pytest.approx(first["token_mean_D"])  # van: sum D / N
    assert first["n_micro_batches"] == 2 and first["truncation_rate"] == 0.5
    assert first["kl_to_base"] == 0.0 and first["probe_D"] > 0  # B = 0: the step-0 policy is the base model
    assert rows[1]["probe_D"] is None and rows[2]["kl_to_base"] > 0 and rows[2]["probe_D"] > 0

    # one parquet per step, one row per rollout, per-token arrays aligned with the completion tokens
    adapter_ids = []
    for s in range(3):
        table = _parquet(run, s)
        assert table.schema.names == train_opsd.rollout_schema().names
        rollouts = table.to_pylist()
        assert len(rollouts) == 4 and {r["step"] for r in rollouts} == {s} and {r["arm"] for r in rollouts} == {"van"}
        for r in rollouts:
            n = r["completion_len"]
            assert n == len(r["completion_token_ids"]) == len(r["D"]) == len(r["sampler_logprobs"])
            assert n == len(r["student_logprob_sampled"]) == len(r["teacher_logprob_sampled"])
            assert r["truncated"] == (r["finish_reason"] == "length")
            # an EOS that vLLM returned is a completion token: it is scored and carries D like any other
            assert (r["completion_token_ids"][-1] == EOS) is (not r["truncated"])
            assert r["D"][-1] > 0 and r["temperature"] == 1.0 and r["grade_status"] == "ok"
        adapter_ids.append(rollouts[0]["adapter_id"])
        assert len({r["adapter_id"] for r in rollouts}) == 1
    assert len(set(adapter_ids)) == 3  # new weights every step ...
    assert len({c["lora_id"] for c in engine.calls}) == 3  # ... so vLLM gets a new adapter id every step
    assert all(c["logprobs"] == {0} and c["n"] == {2} and Path(c["lora_path"]).name == "adapter_current"
               for c in engine.calls)

    # checkpoints: adapters at checkpoint/eval/fork/final steps, fork state at K, resume state at the end
    assert sorted(p.name for p in (run / "adapters").iterdir()) == ["step_0002", "step_0003"]
    assert {"state.json", "optimizer.pt", "rng.pt", "adapter"} <= {p.name for p in (run / "fork_step0002").iterdir()}
    assert checkpoint.read_state_meta(run / "fork_step0002")["step"] == 2
    assert checkpoint.read_state_meta(run / "resume")["step"] == 3

    # evals: the training engine and grading pool, at eval_steps, on the step's adapter
    assert [c["adapter_path"] for c in env.eval_calls] == [run / "adapters" / "step_0002",
                                                           run / "adapters" / "step_0003"]
    assert [c["output_dir"] for c in env.eval_calls] == [run / "eval" / "step_0002", run / "eval" / "step_0003"]
    assert all(c["llm"] is engine and c["grader"] is FakeGradingPool.instances[0] and c["limit"] is None
               for c in env.eval_calls)
    assert len(FakeGradingPool.instances) == 1
    evals = read_rows(run / "evals.jsonl")
    assert [e["step"] for e in evals] == [0, 2, 3] and evals[0]["evals"]["math500"]["score"] == 0.4

    tops = read_rows(run / "top_tokens.jsonl")
    assert [t["step"] for t in tops] == [1, 2, 3]
    D = [t["D"] for t in tops[0]["tokens"]]
    assert len(D) == 5 and D == sorted(D, reverse=True)
    assert all("[[" in t["context"] and t["w"] > 0 for t in tops[0]["tokens"])
    assert len(pq.read_table(run / "probe_set.parquet").to_pylist()) == 2

    meta = runmeta.read_run_meta(run)["stages"]["phaseA"]
    assert meta["status"] == "done" and meta["phaseA"]["start_step"] == 0
    assert meta["phaseA"]["config_hash"] == train_opsd.config_hash(env.cfg)
    assert runmeta.read_json(run / "timing.json")["phaseA"]["steps_done"] == 3


def test_resume_redoes_the_steps_after_the_checkpoint_exactly(env):
    run = env.run_dir
    real_save_state = checkpoint.save_state

    def crash_at_last_resume_save(path, **kwargs):
        if Path(path).name == "resume" and kwargs["meta"]["step"] == 3:
            raise RuntimeError("simulated crash")
        return real_save_state(path, **kwargs)

    env.monkeypatch.setattr(checkpoint, "save_state", crash_at_last_resume_save)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train_opsd.train(env.cfg)
    assert [r["step"] for r in read_rows(run / "metrics.jsonl")] == [1, 2, 3]  # row 3 went out before the crash
    assert checkpoint.read_state_meta(run / "resume")["step"] == 2
    assert runmeta.read_run_meta(run)["stages"]["phaseA"]["status"] == "failed"

    env.monkeypatch.setattr(checkpoint, "save_state", real_save_state)
    train_opsd.train(env.cfg)
    resumed = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in resumed] == [1, 2, 3]  # step 3 was redone and its row replaced, not duplicated
    assert [t["step"] for t in read_rows(run / "top_tokens.jsonl")] == [1, 2, 3]
    assert [e["step"] for e in read_rows(run / "evals.jsonl")] == [0, 2, 3]
    engine = env.engines[-1]
    step2_ids = train_opsd.PromptSchedule([ex["id"] for ex in env.pool], 0, 2).step_ids(2)
    assert [c["seeds"] for c in engine.calls] == [[train_opsd.rollout_seed(0, 2, i) for i in step2_ids]]
    assert runmeta.read_run_meta(run)["stages"]["phaseA"]["phaseA"]["start_step"] == 2

    # identical to a run that never stopped: weights, and the redone step's numbers
    env.cfg["run_dir"] = str(env.tmp_path / "straight")
    train_opsd.train(env.cfg)
    straight = read_rows(env.tmp_path / "straight" / "metrics.jsonl")
    for key in ("loss", "token_mean_D", "grad_norm_preclip", "reward_mean", "probe_D", "kl_to_base"):
        assert resumed[2][key] == pytest.approx(straight[2][key], rel=1e-6), key
    a = _adapter_tensors(run / "adapters" / "step_0003")
    b = _adapter_tensors(env.tmp_path / "straight" / "adapters" / "step_0003")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_excluded_prompts_are_never_sampled_and_run_meta_records_them(env):
    env.cfg["train"].update(steps=2, eval_steps=[2], exclude_ids=["math-train-algebra-0"])
    train_opsd.train(env.cfg)
    kept = sorted(ex["id"] for ex in env.pool if ex["id"] != "math-train-algebra-0")
    schedule = train_opsd.PromptSchedule(kept, 0, 2)  # the order is built from the pool without the id
    assert [c["seeds"] for c in env.engines[0].calls] == [
        [train_opsd.rollout_seed(0, s, i) for i in schedule.step_ids(s)] for s in range(2)]
    sampled = {r["prompt_id"] for s in range(2) for r in _parquet(env.run_dir, s).to_pylist()}
    assert len(sampled) == 4 and "math-train-algebra-0" not in sampled
    pool_meta = runmeta.read_run_meta(env.run_dir)["stages"]["phaseA"]["phaseA"]["pool"]
    assert pool_meta["excluded_ids"] == ["math-train-algebra-0"]
    assert (pool_meta["n_prompts"], pool_meta["n_in_pool_file"]) == (5, 6)


def test_the_shipped_exclusions_are_in_the_committed_pool(phase_a_cfg):
    """A misspelt id in configs/phaseA.yaml would stop the GPU run at start (load_pool); catch it here."""
    tc = phase_a_cfg["train"]
    assert set(tc["exclude_ids"]) <= {row["id"] for row in read_rows(resolve_path(tc["pool_file"]))}


def test_heldout_ids_reads_the_committed_heldout_file():
    """promote_phase0.py writes math500 and gsm8k_test as id strings, critic_heldout as records."""
    heldout = json.loads(resolve_path("data/heldout.json").read_text(encoding="utf-8"))
    ids = {key: train_opsd.heldout_ids(heldout.get(key)) for key in ("math500", "gsm8k_test", "critic_heldout")}
    for key, values in ids.items():
        assert values and all(isinstance(i, str) for i in values), key
    assert len(ids["critic_heldout"]) == 200


def test_refuses_to_resume_another_run_but_accepts_operational_changes(env):
    train_opsd.train(env.cfg)
    env.cfg["train"]["arm"] = "sq"
    with pytest.raises(train_opsd.ResumeError, match="train.arm=van"):
        train_opsd.train(env.cfg)
    env.cfg["train"].update(arm="van", lr=2.0e-3)
    with pytest.raises(train_opsd.ResumeError, match="config_hash"):
        train_opsd.train(env.cfg)
    # more steps and smaller micro-batches do not change the trajectory: the run continues at step 4
    env.cfg["train"].update(lr=1.0e-3, steps=4, micro_batch_tokens=400)
    train_opsd.train(env.cfg)
    rows = read_rows(env.run_dir / "metrics.jsonl")
    assert [r["step"] for r in rows] == [1, 2, 3, 4] and rows[3]["n_micro_batches"] == 4


def test_arms_share_prompts_seeds_and_initial_adapter(env):
    """Common random numbers: van and sq with one seed sample the same prompts with the same seeds."""
    env.cfg["train"]["steps"] = 1
    runs = {}
    for arm, seed in (("van", 0), ("sq", 0), ("van", 1)):
        env.cfg["train"].update(arm=arm, seed=seed)
        env.cfg["run_dir"] = str(env.tmp_path / f"{arm}-s{seed}")
        train_opsd.train(env.cfg)
        runs[arm, seed] = (env.engines[-1].calls[0], _parquet(Path(env.cfg["run_dir"]), 0).to_pylist(),
                           read_rows(Path(env.cfg["run_dir"]) / "metrics.jsonl")[0])
    (van_call, van_rows, van_m), (sq_call, sq_rows, sq_m) = runs["van", 0], runs["sq", 0]
    assert van_call["prompts"] == sq_call["prompts"] and van_call["seeds"] == sq_call["seeds"]
    assert [r["completion_token_ids"] for r in van_rows] == [r["completion_token_ids"] for r in sq_rows]
    assert van_rows[0]["adapter_id"] == sq_rows[0]["adapter_id"]  # same seeded LoRA init
    assert [r["D"] for r in van_rows] == [r["D"] for r in sq_rows]  # same step-0 policy and teacher
    D = [d for r in van_rows for d in r["D"]]
    assert van_m["loss"] == pytest.approx(sum(D) / len(D), rel=1e-5)
    assert sq_m["loss"] == pytest.approx(sum(d * d for d in D) / sum(D), rel=1e-5)
    assert sq_m["grad_norm_preclip"] != van_m["grad_norm_preclip"]
    other_call = runs["van", 1][0]
    assert other_call["seeds"] != van_call["seeds"]
    assert runs["van", 1][1][0]["adapter_id"] != van_rows[0]["adapter_id"]


def test_cli_rejects_a_bad_config():
    with pytest.raises(SystemExit) as exc:
        train_opsd.main(["train.arm=jsd"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------------- pure pieces


def test_prompt_schedule_is_seeded_covers_each_epoch_and_wraps():
    ids = [f"p{i}" for i in range(7)]
    schedule = train_opsd.PromptSchedule(list(reversed(ids)), seed=0, prompts_per_step=3)
    flat = [i for s in range(5) for i in schedule.step_ids(s)]  # 15 positions: 7 + 7 + 1
    expected = sorted(ids)
    random.Random(derive_seed(0, "phaseA", "order")).shuffle(expected)
    assert flat[:7] == schedule.epoch_order(0) == expected
    assert flat[7:14] == schedule.epoch_order(1) and sorted(flat[7:14]) == ids and flat[7:14] != flat[:7]
    assert flat[14] == schedule.epoch_order(2)[0]
    assert train_opsd.PromptSchedule(ids, 0, 3).step_ids(4) == schedule.step_ids(4)  # input order is irrelevant
    assert train_opsd.PromptSchedule(ids, 1, 3).epoch_order(0) != expected
    assert train_opsd.rollout_seed(0, 1, "p1") == derive_seed(0, "phaseA", "rollout", 1, "p1")
    assert len({train_opsd.rollout_seed(seed, s, "p1") for seed in (0, 1) for s in range(3)}) == 6
    with pytest.raises(ValueError, match="fewer"):
        train_opsd.PromptSchedule(ids[:2], 0, 3)


def test_config_validation(phase_a_cfg):
    train_opsd.validate_config(phase_a_cfg)
    tc = phase_a_cfg["train"]
    assert tc["prompts_per_step"] * tc["rollouts_per_prompt"] == 128 and tc["lr"] == 5.0e-6
    assert isinstance(tc["lr"], float) and isinstance(tc["eps"], float)
    assert phase_a_cfg["engine"]["gpu_memory_utilization"] == 0.40
    assert phase_a_cfg["sampling"]["max_new_tokens"] == 2048  # Phase A does not change sampling
    assert train_opsd.run_dir_for(phase_a_cfg) == resolve_path("runs/phaseA/van-s0")
    for bad, match in [({"arm": "jsd"}, "arm"), ({"prompts_per_step": 16}, "sequences_per_step"),
                       ({"lr": "5e-6"}, "5.0e-6"), ({"eval_steps": [0]}, "eval_steps"), ({"betas": [0.9]}, "betas"),
                       ({"exclude_ids": "math-train-algebra-0"}, "exclude_ids"), ({"exclude_ids": None}, "exclude_ids"),
                       ({"exclude_ids": ["a", "b", "a"]}, "more than once")]:
        cfg = copy.deepcopy(phase_a_cfg)
        cfg["train"].update(bad)
        with pytest.raises(ConfigError, match=match):
            train_opsd.validate_config(cfg)
    cfg = copy.deepcopy(phase_a_cfg)
    cfg["lora"]["r"] = 128
    with pytest.raises(ConfigError, match="max_lora_rank"):
        train_opsd.validate_config(cfg)


def test_config_hash_ignores_operational_settings_only(phase_a_cfg):
    h = train_opsd.config_hash(phase_a_cfg)
    cfg = copy.deepcopy(phase_a_cfg)
    cfg["train"].update(steps=200, micro_batch_tokens=4096, eval_steps=[10], gradient_checkpointing=False)
    cfg["hub"]["push_every"] = 5
    cfg["engine"]["gpu_memory_utilization"] = 0.3
    cfg["grading"]["num_workers"] = 2
    cfg["run_dir"] = "runs/elsewhere"
    assert train_opsd.config_hash(cfg) == h
    for section, key, value in [("train", "lr", 1.0e-5), ("train", "arm", "sq"), ("train", "seed", 1),
                                ("train", "warmup_steps", 0), ("train", "exclude_ids", []), ("lora", "r", 32),
                                ("sampling", "max_new_tokens", 1024), ("grading", "timeout_s", 30),
                                ("engine", "extra_kwargs", {"dtype": "float16"})]:
        cfg = copy.deepcopy(phase_a_cfg)
        cfg[section][key] = value
        assert train_opsd.config_hash(cfg) != h, key
    # a5c1e99's formula left the whole grading section and engine.extra_kwargs out
    cfg = copy.deepcopy(phase_a_cfg)
    cfg["grading"]["timeout_s"] = 30
    cfg["engine"]["extra_kwargs"] = {"dtype": "float16"}
    assert train_opsd.config_hash_v1(cfg) == train_opsd.config_hash_v1(phase_a_cfg) != h


def test_resume_needs_the_same_grading_timeout_but_not_the_same_worker_count(env):
    train_opsd.train(env.cfg)
    meta = checkpoint.read_state_meta(env.run_dir / "resume")
    assert (meta["hash_version"], meta["config_hash"]) == (train_opsd.HASH_VERSION, train_opsd.config_hash(env.cfg))
    env.cfg["train"]["steps"] = 4
    env.cfg["grading"]["timeout_s"] = 30  # a slow answer that scored 0 at 10 s may now score 1: other rewards
    with pytest.raises(train_opsd.ResumeError, match="config_hash"):
        train_opsd.train(env.cfg)
    env.cfg["grading"].update(timeout_s=10, num_workers=3)  # the worker count does not change any reward
    train_opsd.train(env.cfg)
    assert [r["step"] for r in read_rows(env.run_dir / "metrics.jsonl")] == [1, 2, 3, 4]


def test_resume_needs_a_clean_tree_and_resume_history_keeps_every_start(env, caplog):
    train_opsd.train(env.cfg)
    first = env.git.head()
    meta = checkpoint.read_state_meta(env.run_dir / "resume")
    assert (meta["git_commit"], meta["git_dirty"]) == (first, False)  # the checkout the run started from
    env.cfg["train"]["steps"] = 4
    for how in DIRTY:  # modified, staged, untracked
        env.git.make_dirty(how)
        with pytest.raises(train_opsd.ResumeError, match="the git tree has uncommitted changes"):
            train_opsd.train(env.cfg)
        env.git.clean()
    env.git.write("src/critic_handoff/losses.py", "# changed\n")  # another commit is only logged, never refused
    second = env.git.commit("change losses.py")
    caplog.clear()
    train_opsd.train(env.cfg)
    assert "changed under src/critic_handoff/: ['src/critic_handoff/losses.py']" in caplog.text
    assert [r["step"] for r in read_rows(env.run_dir / "metrics.jsonl")] == [1, 2, 3, 4]
    history = runmeta.read_run_meta(env.run_dir)["stages"]["phaseA"]["resume_history"]
    assert [(h["start_step"], h["commit"], h["dirty"]) for h in history] == [(0, first, False), (3, second, False)]
    assert all(h["started_at"] for h in history)  # the refused attempts never started

    # a fresh start from a dirty tree runs (main's --allow_dirty) and records it; its state is never resumed
    env.git.make_dirty("untracked")
    env.cfg["run_dir"] = str(env.tmp_path / "dirty")
    train_opsd.train(env.cfg)
    assert checkpoint.read_state_meta(env.tmp_path / "dirty" / "resume")["git_dirty"] is True
    env.git.clean()
    env.cfg["train"]["steps"] = 5
    with pytest.raises(train_opsd.ResumeError, match="started with uncommitted changes"):
        train_opsd.train(env.cfg)


def test_states_without_git_fields_resume_as_before_and_history_keeps_the_older_start(env):
    train_opsd.train(env.cfg)
    path = env.run_dir / "resume" / "state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    del state["git_commit"], state["git_dirty"]  # what 2666a3e wrote
    path.write_text(json.dumps(state), encoding="utf-8")
    meta_path = env.run_dir / "run_meta.json"
    run_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del run_meta["stages"]["phaseA"]["resume_history"]  # a run_meta from before the list existed
    meta_path.write_text(json.dumps(run_meta), encoding="utf-8")
    env.git.make_dirty("modified")  # no git fields: no clean-tree check, as before
    env.cfg["train"]["steps"] = 4
    train_opsd.train(env.cfg)
    assert [r["step"] for r in read_rows(env.run_dir / "metrics.jsonl")] == [1, 2, 3, 4]
    history = runmeta.read_run_meta(env.run_dir)["stages"]["phaseA"]["resume_history"]
    assert [(h["start_step"], h["dirty"]) for h in history] == [(0, False), (3, True)]  # the older start survives


def test_a_resume_state_written_by_a5c1e99_still_resumes_with_the_same_settings(env):
    train_opsd.train(env.cfg)
    path = env.run_dir / "resume" / "state.json"
    legacy = json.loads(path.read_text(encoding="utf-8"))
    del legacy["hash_version"], legacy["git_commit"], legacy["git_dirty"]  # what a5c1e99 wrote, with
    legacy["config_hash"] = train_opsd.config_hash_v1(env.cfg)  # the old formula's hash
    path.write_text(json.dumps(legacy), encoding="utf-8")
    env.cfg["train"]["steps"] = 4
    env.cfg["grading"]["timeout_s"] = 30  # the old hash ignores it; run_meta.json recorded 10
    with pytest.raises(train_opsd.ResumeError, match="grading.timeout_s: 10 in run_meta.json, now 30"):
        train_opsd.train(env.cfg)
    env.cfg["grading"]["timeout_s"] = 10
    env.cfg["train"]["lr"] = 2.0e-3  # in both formulas
    with pytest.raises(train_opsd.ResumeError, match="a5c1e99 formula"):
        train_opsd.train(env.cfg)
    env.cfg["train"]["lr"] = 1.0e-3
    train_opsd.train(env.cfg)
    assert [r["step"] for r in read_rows(env.run_dir / "metrics.jsonl")] == [1, 2, 3, 4]
    assert checkpoint.read_state_meta(env.run_dir / "resume")["hash_version"] == train_opsd.HASH_VERSION


def test_summarize_step_and_top_tokens():
    items = [
        {"prompt_id": "a", "sample_idx": 0, "D": [0.1, 0.3, 2.0], "r": [0.0, 0.1, 0.2], "logp_s": [-1.0] * 3,
         "sampler_logprobs": [-1.1, -0.9, -1.0], "answer": [False, False, True], "reward": 1, "truncated": False,
         "completion_token_ids": [65, 66, 67]},
        {"prompt_id": "b", "sample_idx": 1, "D": [0.2, 0.2], "r": [0.1, 0.1], "logp_s": [-2.0, -2.0],
         "sampler_logprobs": [-2.0, -1.8], "answer": [False, False], "reward": 0, "truncated": True,
         "completion_token_ids": [68, 69]},
    ]
    van, sq = train_opsd.summarize_step(items, "van"), train_opsd.summarize_step(items, "sq")
    assert van["loss"] == pytest.approx(2.8 / 5) == van["token_mean_D"]
    assert sq["loss"] == pytest.approx((0.01 + 0.09 + 4.0 + 0.04 + 0.04) / 2.8)
    assert van["answer_share_of_D"] == pytest.approx(2.0 / 2.8) == van["top1pct_share_of_D"]
    assert van["sampler_gap"] == pytest.approx(0.4 / 5) and van["sampler_gap_signed"] == pytest.approx(0.2 / 5)
    assert (van["reward_mean"], van["truncation_rate"], van["finished_accuracy"]) == (0.5, 0.5, 1.0)
    assert van["mean_completion_len"] == 2.5 and van["n_tokens"] == 5 and van["D_max"] == 2.0
    assert van["sq_w_max"] == pytest.approx(2.0 / (2.8 / 5)) and 0 < van["sq_eff_token_frac"] < 1

    top = train_opsd.top_tokens(items, StubChatTokenizer(), k=2, context=1)
    assert [(t["prompt_id"], t["t"]) for t in top] == [("a", 2), ("a", 1)]
    assert top[0]["token"] == "C" and top[0]["context"] == "B[[C]]" and top[0]["w"] == pytest.approx(2.0 / 0.56)
    assert len(train_opsd.top_tokens(items, StubChatTokenizer(), k=10, context=1)) == 5


def test_reset_after_removes_the_steps_to_redo(tmp_path):
    run = tmp_path
    for name in ("metrics.jsonl", "top_tokens.jsonl"):
        data.append_jsonl(run / name, [{"step": s} for s in (1, 2, 3)])
    data.append_jsonl(run / "evals.jsonl", [{"step": 0}, {"step": 2}, {"step": 3}])
    (run / "rollouts").mkdir()
    for name in ("step_0000.parquet", "step_0001.parquet", "step_0002.parquet", "step_0002.parquet.tmp"):
        (run / "rollouts" / name).touch()
    for parent in ("adapters", "eval"):
        for s in (2, 3):
            (run / parent / f"step_{s:04d}").mkdir(parents=True)
    (run / "adapters" / "step_0003.tmp").mkdir()
    (run / "fork_step0002").mkdir()
    (run / "fork_step0003").mkdir()
    (run / "probe_set.parquet").touch()

    train_opsd.reset_after(run, 2)
    assert [r["step"] for r in read_rows(run / "metrics.jsonl")] == [1, 2]
    assert [r["step"] for r in read_rows(run / "evals.jsonl")] == [0, 2]
    assert sorted(p.name for p in (run / "rollouts").iterdir()) == ["step_0000.parquet", "step_0001.parquet"]
    assert [p.name for p in (run / "adapters").iterdir()] == ["step_0002"]
    assert [p.name for p in (run / "eval").iterdir()] == ["step_0002"]
    assert (run / "fork_step0002").exists() and not (run / "fork_step0003").exists()
    assert (run / "probe_set.parquet").exists()

    train_opsd.reset_after(run, 0)  # a fresh start: everything goes, the step-0 eval row included
    assert read_rows(run / "metrics.jsonl") == [] and read_rows(run / "evals.jsonl") == []
    assert not any((run / "rollouts").iterdir()) and not any((run / "adapters").iterdir())
    assert not (run / "probe_set.parquet").exists() and not (run / "fork_step0002").exists()


def test_step0_eval_row_needs_the_same_settings(env):
    row, problems = train_opsd.step0_eval_row(env.cfg)
    assert problems == [] and row["step"] == 0 and row["evals"]["math500"]["score"] == 0.4
    summary = json.loads((env.files / "step0.json").read_text(encoding="utf-8"))
    summary["sampling"]["max_new_tokens"] = 1024  # e.g. Phase 0's eval at the old cap
    (env.files / "step0.json").write_text(json.dumps(summary), encoding="utf-8")
    env.cfg["train"]["eval_limit"] = 50
    row, problems = train_opsd.step0_eval_row(env.cfg)
    assert row is None and len(problems) == 2
    assert "max_new_tokens': 1024" in problems[0] and problems[1].startswith("limit=None")

    train_opsd.train(env.cfg)  # no matching baseline: no step-0 row, the run goes on
    assert [e["step"] for e in read_rows(env.run_dir / "evals.jsonl")] == [2, 3]


def test_load_pool_joins_by_id_and_guards_the_ids(env):
    pool, stats = train_opsd.load_pool(env.cfg)
    assert [ex["id"] for ex in pool] == sorted(ex["id"] for ex in env.pool)
    assert all(ex["p_hat"] == 0.5 and ex["solution"].startswith("Reasoning") for ex in pool)
    assert stats["fingerprint"] == data.pool_fingerprint(pool) and stats["n_prompts"] == 6
    assert stats["excluded_ids"] == [] and stats["n_in_pool_file"] == 6

    # train.exclude_ids: dropped from the pool, recorded (sorted), and part of the fingerprint a resume checks
    env.cfg["train"]["exclude_ids"] = ["math-train-algebra-4", "gsm8k-train-1"]
    kept, kept_stats = train_opsd.load_pool(env.cfg)
    assert [ex["id"] for ex in kept] == [ex["id"] for ex in pool
                                         if ex["id"] not in ("gsm8k-train-1", "math-train-algebra-4")]
    assert (kept_stats["n_prompts"], kept_stats["n_in_pool_file"]) == (4, 6)
    assert kept_stats["excluded_ids"] == ["gsm8k-train-1", "math-train-algebra-4"]
    assert kept_stats["fingerprint"] == data.pool_fingerprint(kept) != stats["fingerprint"]
    env.cfg["train"]["exclude_ids"] = ["gsm8k-train-1", "gsm8k-train-11"]  # a typo: not in pool.jsonl
    with pytest.raises(ValueError, match=r"exclude_ids lists ids that are not in pool.jsonl: \['gsm8k-train-11'\]"):
        train_opsd.load_pool(env.cfg)

    # the checks cover every id the file lists: excluding an id hides neither a held-out id nor a missing one
    env.cfg["train"]["exclude_ids"] = ["gsm8k-train-1"]
    heldout_path = env.files / "heldout.json"
    heldout = json.loads(heldout_path.read_text(encoding="utf-8"))
    heldout["critic_heldout"].append({"id": "gsm8k-train-1", "source": "gsm8k", "level": None, "p_hat": 0.5})
    heldout_path.write_text(json.dumps(heldout), encoding="utf-8")
    with pytest.raises(ValueError, match="held-out"):
        train_opsd.load_pool(env.cfg)
    heldout["critic_heldout"].pop()
    heldout["revisions"]["data.gsm8k"] = "0" * 40
    heldout_path.write_text(json.dumps(heldout), encoding="utf-8")
    with pytest.raises(ValueError, match="revisions"):
        train_opsd.load_pool(env.cfg)
    heldout["revisions"] = revisions(env.cfg)
    heldout_path.write_text(json.dumps(heldout), encoding="utf-8")
    with open(env.files / "pool.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": "gsm8k-train-77", "p_hat": 0.5}) + "\n")
    env.cfg["train"]["exclude_ids"] = ["gsm8k-train-77"]
    with pytest.raises(ValueError, match="not in the train pool"):
        train_opsd.load_pool(env.cfg)


def test_checkpoint_and_push_schedules(phase_a_cfg, tmp_path, monkeypatch):
    tc = phase_a_cfg["train"]
    plan = {s: train_opsd.push_plan(s, phase_a_cfg) for s in range(1, 101)}
    assert [s for s, (push, _) in plan.items() if push] == list(range(10, 101, 10))
    assert [s for s, (_, with_resume) in plan.items() if with_resume] == [20, 40, 50, 60, 80, 100]
    assert [s for s in range(1, 101) if train_opsd.needs_adapter(s, tc)] == [10, 20, 25, 30, 40, 50, 60, 70, 75,
                                                                              80, 90, 100]
    calls = []
    monkeypatch.setattr(train_opsd.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    hub = train_opsd.Hub("me/runs", tmp_path, "phaseA/van-s0")
    hub.push("step 10", include_resume=False)
    hub.push("step 20", include_resume=True)

    def excluded(cmd):
        return [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--exclude"]

    assert "resume/**" in excluded(calls[0]) and "resume/**" not in excluded(calls[1])
    assert all("adapter_current/**" in excluded(c) for c in calls)
    assert calls[0][calls[0].index("--path_in_repo") + 1] == "phaseA/van-s0" and calls[0][2] == "push"
    assert train_opsd.Hub(None, tmp_path, "x").push("no repo", include_resume=True) == 0.0 and len(calls) == 2


# ------------------------------------------------------------------------- the sq weight cap and the early stop


def test_the_cap_is_hashed_only_when_set_the_guard_never_and_capped_runs_get_their_own_folder(phase_a_cfg):
    base = copy.deepcopy(phase_a_cfg)
    assert base["train"]["sq_weight_cap_nats"] is None and base["train"]["stop_on_probe_rise"] is None
    before = copy.deepcopy(base)  # a config from before the two keys existed: the same hashes, so runs resume
    del before["train"]["sq_weight_cap_nats"], before["train"]["stop_on_probe_rise"]
    assert train_opsd.config_hash(base) == train_opsd.config_hash(before)
    assert train_opsd.config_hash_v1(base) == train_opsd.config_hash_v1(before)
    sq, capped, guarded = (copy.deepcopy(base) for _ in range(3))
    sq["train"]["arm"] = "sq"
    capped["train"].update(arm="sq", sq_weight_cap_nats=1.4)
    guarded["train"]["stop_on_probe_rise"] = 0.1
    assert train_opsd.config_hash(capped) != train_opsd.config_hash(sq)  # the cap changes the numbers
    assert train_opsd.config_hash_v1(capped) != train_opsd.config_hash_v1(sq)
    assert train_opsd.config_hash(guarded) == train_opsd.config_hash(base)  # the guard is operational
    assert train_opsd.config_hash_v1(guarded) == train_opsd.config_hash_v1(base)
    train_opsd.validate_config(capped)
    assert train_opsd.run_dir_for(capped) == resolve_path("runs/phaseA/sqcap-s0") != train_opsd.run_dir_for(sq)
    assert train_opsd.run_dir_for(sq) == resolve_path("runs/phaseA/sq-s0") and train_opsd.run_name(capped) == "sqcap-s0"
    for update, match in [({"sq_weight_cap_nats": 1.4}, "must be null for train.arm=van"),
                          ({"arm": "sq", "sq_weight_cap_nats": 0.0}, "> 0"),
                          ({"arm": "sq", "sq_weight_cap_nats": -1.0}, "> 0"),
                          ({"arm": "sq", "sq_weight_cap_nats": "1.4"}, "> 0"),
                          ({"stop_on_probe_rise": -0.1}, "fraction >= 0")]:
        cfg = copy.deepcopy(base)
        cfg["train"].update(update)
        with pytest.raises(ConfigError, match=match):
            train_opsd.validate_config(cfg)


def test_a_cap_above_every_D_trains_exactly_like_the_uncapped_sq_arm(env):
    env.cfg["train"].update(arm="sq", steps=2, eval_steps=[2])
    runs = {}
    for label, tau in (("uncapped", None), ("capped", 1.0e6), ("binding", 1.0e-3)):
        env.cfg["train"]["sq_weight_cap_nats"] = tau
        env.cfg["run_dir"] = str(env.tmp_path / label)
        train_opsd.train(env.cfg)
        runs[label] = (_adapter_tensors(env.tmp_path / label / "adapters" / "step_0002"),
                       read_rows(env.tmp_path / label / "metrics.jsonl"))
    (a, rows_a), (b, rows_b), (c, rows_c) = runs["uncapped"], runs["capped"], runs["binding"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)  # bit for bit
    for key in ("loss", "grad_norm_preclip", "sq_w_max", "sq_eff_token_frac"):
        assert [r[key] for r in rows_a] == [r[key] for r in rows_b], key
    assert [r["sq_capped_frac"] for r in rows_a] == [None, None] and [r["sq_capped_frac"] for r in rows_b] == [0, 0]
    assert all(r["sq_capped_frac"] > 0 for r in rows_c) and not all(torch.equal(a[k], c[k]) for k in a)
    state = checkpoint.read_state_meta(env.tmp_path / "binding" / "resume")
    assert state["sq_weight_cap_nats"] == 1.0e-3


def test_capped_and_uncapped_runs_never_share_a_folder_or_a_resume_state(env):
    env.cfg["train"]["arm"] = "sq"
    train_opsd.train(env.cfg)  # uncapped, in env.run_dir
    capped = copy.deepcopy(env.cfg)
    capped["train"].update(sq_weight_cap_nats=1.4, steps=4)
    with pytest.raises(train_opsd.ResumeError, match="train.sq_weight_cap_nats=None"):
        train_opsd.train(capped)  # the run_meta says uncapped
    (env.run_dir / "run_meta.json").unlink()  # without run_meta, the resume state says it
    with pytest.raises(train_opsd.ResumeError, match="sq_weight_cap_nats: saved None, now 1.4"):
        train_opsd.train(capped)

    path = env.run_dir / "resume" / "state.json"  # a state from before the cap (no key) is uncapped: it resumes
    state = json.loads(path.read_text(encoding="utf-8"))
    del state["sq_weight_cap_nats"]
    path.write_text(json.dumps(state), encoding="utf-8")
    env.cfg["train"]["steps"] = 4
    train_opsd.train(env.cfg)
    assert [r["step"] for r in read_rows(env.run_dir / "metrics.jsonl")] == [1, 2, 3, 4]

    capped["run_dir"] = str(env.tmp_path / "capped")  # and the reverse: a capped folder takes no uncapped run
    capped["train"]["steps"] = 2
    train_opsd.train(capped)
    uncapped = copy.deepcopy(env.cfg)
    uncapped["run_dir"] = capped["run_dir"]
    with pytest.raises(train_opsd.ResumeError, match="train.sq_weight_cap_nats=1.4"):
        train_opsd.train(uncapped)


def test_probe_rise_stops_at_step_31_on_the_pre_registered_example():
    sequence = {1: 0.0951, 6: 0.0932, 11: 0.0851, 16: 0.075, 21: 0.0713, 26: 0.0756, 31: 0.0854}  # metrics steps
    history, stops = {}, []
    for step, value in sequence.items():
        history[step - 1] = value  # keyed by policy step s = step - 1, as Trainer.probe_history
        stop = train_opsd.probe_rise(history, step - 1, 0.10)
        if stop:
            stops.append(stop)
        assert train_opsd.probe_rise(history, step - 1, None) is None  # null never stops
    assert [s["step"] for s in stops] == [31]  # 26 is only 6.0% above the minimum 0.0713; 31 is 19.8% above
    assert (stops[0]["running_min"], stops[0]["probe_D"]) == (0.0713, 0.0854)
    assert stops[0]["rise"] == pytest.approx(0.0854 / 0.0713 - 1)
    early = {0: 0.2, 5: 0.1, 10: 0.5}  # a rise before step 21 is not looked at
    assert train_opsd.probe_rise(early, 10, 0.10) is None


def _scripted_probes(monkeypatch, values):
    """probe_D of the policy after s updates is values[s]; kl_to_base is 0."""
    calls = {"n": 0}

    def mean_kl(self, items, kind):
        if kind != "probe_D":
            return 0.0
        calls["n"] += 1
        return values[calls["n"] - 1]

    monkeypatch.setattr(train_opsd.Trainer, "mean_kl", mean_kl)


def test_the_guard_stops_saves_pushes_and_exits_with_code_3(env, monkeypatch, caplog):
    env.cfg["train"].update(steps=6, probe_every=1, eval_steps=[6], stop_on_probe_rise=0.10)
    monkeypatch.setattr(train_opsd, "PROBE_RISE_MIN_STEP", 3)  # the real 21 would need 21 steps on CPU
    pushes = []
    monkeypatch.setattr(train_opsd.Hub, "push", lambda self, message, include_resume: pushes.append(
        (message, include_resume)) or 0.0)
    _scripted_probes(monkeypatch, [0.10, 0.09, 0.08, 0.085, 0.095, 0.2])  # step 4: +6.25%; step 5: +18.75%
    with pytest.raises(train_opsd.EarlyStopped, match="early stop after step 5") as stopped:
        train_opsd.train(env.cfg)
    rows = read_rows(env.run_dir / "metrics.jsonl")
    assert [r["step"] for r in rows] == [1, 2, 3, 4, 5] and "early_stop" not in rows[3]
    assert rows[4]["early_stop"] == stopped.value.info
    assert (stopped.value.info["reason"], stopped.value.info["update_applied"]) == ("probe_rise", True)
    assert checkpoint.read_state_meta(env.run_dir / "resume")["step"] == 5  # saved after the step
    meta = runmeta.read_run_meta(env.run_dir)["stages"]["phaseA"]
    assert meta["status"] == "stopped" and meta["early_stop"]["step"] == 5
    assert pushes and pushes[-1] == ("phaseA van-s0 stopped at step 5", True)

    env.cfg["train"]["stop_on_probe_rise"] = None  # operational: switching it off resumes the same run
    _scripted_probes(monkeypatch, [0.2])
    train_opsd.train(env.cfg)
    assert [r["step"] for r in read_rows(env.run_dir / "metrics.jsonl")] == [1, 2, 3, 4, 5, 6]

    def stopped_train(*args, **kwargs):
        raise train_opsd.EarlyStopped("early stop after step 5: why", {"step": 5})

    monkeypatch.setattr(train_opsd, "train", stopped_train)
    caplog.clear()
    assert train_opsd.main(["--allow_dirty"]) == train_opsd.EXIT_EARLY_STOP == 3
    assert "early stop after step 5: why" in caplog.text


def test_without_the_guard_the_same_probes_never_stop(env, monkeypatch):
    env.cfg["train"].update(steps=6, probe_every=1, eval_steps=[6])
    monkeypatch.setattr(train_opsd, "PROBE_RISE_MIN_STEP", 3)
    _scripted_probes(monkeypatch, [0.10, 0.09, 0.08, 0.085, 0.095, 0.2])
    train_opsd.train(env.cfg)
    rows = read_rows(env.run_dir / "metrics.jsonl")
    assert [r["step"] for r in rows] == [1, 2, 3, 4, 5, 6] and not any("early_stop" in r for r in rows)


def test_a_nan_loss_stops_at_once_without_applying_the_update(env, monkeypatch):
    env.cfg["train"].update(steps=3, stop_on_probe_rise=0.10)
    current, snapshot = {}, {}
    real_step, real_backward = train_opsd.Trainer.step, losses.opsd_backward

    def step(self, s):
        current["s"] = s
        if s == 1:
            snapshot.update({n: p.detach().clone() for n, p in self.model.named_parameters() if p.requires_grad})
        return real_step(self, s)

    def backward(*args, **kwargs):
        stats = real_backward(*args, **kwargs)
        nan = float("nan")
        return dataclasses.replace(stats, sum_D=nan, sum_c=nan, sum_cD=nan) if current["s"] == 1 else stats

    monkeypatch.setattr(train_opsd.Trainer, "step", step)
    monkeypatch.setattr(losses, "opsd_backward", backward)
    with pytest.raises(train_opsd.EarlyStopped, match="early stop at step 2: the loss is nan") as stopped:
        train_opsd.train(env.cfg)
    assert (stopped.value.info["reason"], stopped.value.info["update_applied"]) == ("non_finite", False)
    rows = read_rows(env.run_dir / "metrics.jsonl")
    assert [r["step"] for r in rows] == [1, 2] and rows[1]["early_stop"]["reason"] == "non_finite"
    assert checkpoint.read_state_meta(env.run_dir / "resume")["step"] == 1  # the state before the bad step
    saved = _adapter_tensors(env.run_dir / "resume" / "adapter")
    assert len(saved) == len(snapshot) and all(  # the update was not applied: the weights of the step-2 start
        any(torch.equal(t, w) for w in snapshot.values()) for t in saved.values())
    assert runmeta.read_run_meta(env.run_dir)["stages"]["phaseA"]["status"] == "stopped"


# ------------------------------------------------------------------------------------ the teacher thinking


def test_a_thinking_teacher_scores_the_same_rollouts_after_the_bare_assistant_header(env):
    """train.teacher_thinking: the teacher prompt is the thinking-off one without its empty think block, the student
    and its samples do not change, and the student's tokens follow the teacher prompt directly."""
    from critic_handoff import prompts

    env.cfg["train"].update(steps=2, eval_steps=[2], probe_rollouts=4)  # probe set = all 2 x 2 rollouts of step 0
    runs = {}
    for label, thinking in (("off", False), ("on", True)):
        env.cfg["train"]["teacher_thinking"] = thinking
        env.cfg["run_dir"] = str(env.tmp_path / label)
        train_opsd.train(env.cfg)
        run = env.tmp_path / label
        runs[label] = SimpleNamespace(call=env.engines[-1].calls[0], rows=_parquet(run, 0).to_pylist(),
                                      metrics=read_rows(run / "metrics.jsonl"),
                                      probe=pq.read_table(run / "probe_set.parquet").to_pylist(),
                                      state=checkpoint.read_state_meta(run / "resume"))
    off, on = runs["off"], runs["on"]
    assert on.call["prompts"] == off.call["prompts"] and on.call["seeds"] == off.call["seeds"]  # the same student
    assert [r["completion_token_ids"] for r in on.rows] == [r["completion_token_ids"] for r in off.rows]
    assert [r["student_prompt_ids"] for r in on.probe] == [r["student_prompt_ids"] for r in off.probe]
    decode = StubChatTokenizer().decode
    for r_on, r_off in zip(on.probe, off.probe):
        teacher_on, teacher_off = decode(r_on["teacher_prompt_ids"]), decode(r_off["teacher_prompt_ids"])
        prompts.check_thinking_on(teacher_on)
        prompts.check_thinking_off(teacher_off)
        assert teacher_off == teacher_on + "<think>\n\n</think>\n\n"  # the one difference
        prompts.check_thinking_off(decode(r_on["student_prompt_ids"]))
    assert len(on.probe) == 4 and len({r["prompt_id"] for r in on.probe}) == 2  # every prompt of step 0
    assert [r["D"] for r in on.rows] != [r["D"] for r in off.rows]  # another teacher, other D
    for a, b in zip(on.rows, off.rows):  # the same student scores, up to micro-batch composition
        assert a["student_logprob_sampled"] == pytest.approx(b["student_logprob_sampled"], abs=1e-5)

    # logged only when the teacher thinks: D at position 0, D over the rest, the share of texts with <think>
    D = [r["D"] for r in on.rows]
    first = on.metrics[0]
    assert first["D_t0_mean"] == pytest.approx(sum(d[0] for d in D) / len(D), rel=1e-6)
    rest = [x for d in D for x in d[1:]]
    assert first["D_rest_mean"] == pytest.approx(sum(rest) / len(rest), rel=1e-6)
    assert first["think_tag_rate"] == 0.0  # the fake engine never writes <think>
    assert not {"D_t0_mean", "D_rest_mean", "think_tag_rate"} & set(off.metrics[0])
    assert (on.state["teacher_thinking"], off.state["teacher_thinking"]) == (True, False)
    meta = runmeta.read_run_meta(env.tmp_path / "on")["stages"]["phaseA"]
    assert meta["config"]["train"]["teacher_thinking"] is True
    assert meta["phaseA"]["config_hash"] == train_opsd.config_hash(env.cfg) != off.state["config_hash"]


def test_thinking_and_non_thinking_teacher_runs_never_share_a_folder_or_a_resume_state(env):
    train_opsd.train(env.cfg)  # teacher thinking off, in env.run_dir
    thinking = copy.deepcopy(env.cfg)
    thinking["train"].update(teacher_thinking=True, steps=4)
    with pytest.raises(train_opsd.ResumeError, match="train.teacher_thinking=False"):
        train_opsd.train(thinking)  # the run_meta says the teacher did not think
    (env.run_dir / "run_meta.json").unlink()  # without run_meta, the resume state says it
    with pytest.raises(train_opsd.ResumeError, match="teacher_thinking: saved False, now True"):
        train_opsd.train(thinking)

    path = env.run_dir / "resume" / "state.json"  # a state from before the key (none) had a non-thinking teacher
    state = json.loads(path.read_text(encoding="utf-8"))
    del state["teacher_thinking"]
    path.write_text(json.dumps(state), encoding="utf-8")
    env.cfg["train"]["steps"] = 4
    train_opsd.train(env.cfg)
    assert [r["step"] for r in read_rows(env.run_dir / "metrics.jsonl")] == [1, 2, 3, 4]

    thinking["run_dir"] = str(env.tmp_path / "tthink")  # and the reverse: a thinking-teacher folder takes no other run
    thinking["train"]["steps"] = 2
    train_opsd.train(thinking)
    plain = copy.deepcopy(env.cfg)
    plain["run_dir"] = thinking["run_dir"]
    with pytest.raises(train_opsd.ResumeError, match="train.teacher_thinking=True"):
        train_opsd.train(plain)


def test_the_tthink_config_differs_from_phase_a_only_by_the_teacher_and_the_probe_size(phase_a_cfg):
    from critic_handoff.config import load_config

    cfg = load_config("configs/phaseA_tthink.yaml")
    train_opsd.validate_config(cfg)
    tc = cfg["train"]
    assert tc["teacher_thinking"] is True and phase_a_cfg["train"]["teacher_thinking"] is False
    assert tc["probe_rollouts"] == tc["prompts_per_step"] * tc["rollouts_per_prompt"] == 128  # 32 prompts, not 4
    assert phase_a_cfg["train"]["probe_rollouts"] == 16
    same = copy.deepcopy(cfg)
    same["train"].update(teacher_thinking=False, probe_rollouts=16)
    assert same == phase_a_cfg  # nothing else differs
    assert train_opsd.run_dir_for(cfg) == resolve_path("runs/phaseA/van-tthink-s0")
    assert train_opsd.run_name(load_config("configs/phaseA_tthink.yaml", ["train.arm=sq", "train.seed=1"])) == \
        "sq-tthink-s1"
    capped = load_config("configs/phaseA_tthink.yaml", ["train.arm=sq", "train.sq_weight_cap_nats=1.40"])
    assert train_opsd.run_name(capped) == "sqcap-tthink-s0"
    # hashed when true, dropped when false: the variant never resumes a plain run's state
    assert train_opsd.config_hash(cfg) != train_opsd.config_hash(phase_a_cfg)
    assert train_opsd.config_hash(same) == train_opsd.config_hash(phase_a_cfg)  # probe_rollouts is operational
    bad = copy.deepcopy(cfg)
    bad["train"]["teacher_thinking"] = "yes"
    with pytest.raises(ConfigError, match="teacher_thinking must be true or false"):
        train_opsd.validate_config(bad)


def test_thinking_stats():
    items = [{"D": [5.0, 0.1, 0.3], "text": "<think>\nhmm</think> \boxed{1}"},
             {"D": [3.0], "text": "so \boxed{2}"},
             {"D": [], "text": ""}]
    out = train_opsd.thinking_stats(items)
    assert out["D_t0_mean"] == pytest.approx(4.0) and out["D_rest_mean"] == pytest.approx(0.2)
    assert out["think_tag_rate"] == pytest.approx(1 / 3)
    assert train_opsd.thinking_stats([]) == {"D_t0_mean": None, "D_rest_mean": None, "think_tag_rate": None}


# ------------------------------------------------------------------------- integrity: stops, env, logs, probe


def test_a_sampler_gap_above_the_threshold_stops_before_the_update(env, monkeypatch):
    env.cfg["train"].update(steps=3, sampler_gap_stop=0.05)
    current, snapshot = {}, {}
    real_step = train_opsd.Trainer.step

    def step(self, s):
        current["s"] = s
        if s == 1:
            snapshot.update({n: p.detach().clone() for n, p in self.model.named_parameters() if p.requires_grad})
        return real_step(self, s)

    monkeypatch.setattr(train_opsd.Trainer, "step", step)
    monkeypatch.setattr(train_opsd, "sampler_gap", lambda items: 0.2 if current["s"] == 1 else 0.01)
    with pytest.raises(train_opsd.EarlyStopped, match="early stop at step 2: the sampler gap is 0.2 nats") as stop:
        train_opsd.train(env.cfg)
    info = stop.value.info
    assert info == {"reason": "sampler_gap", "step": 2, "value": 0.2, "threshold": 0.05, "update_applied": False,
                    "state_step": 1}
    rows = read_rows(env.run_dir / "metrics.jsonl")
    assert [r["step"] for r in rows] == [1, 2] and "early_stop" not in rows[0]  # step 1 (gap 0.01) went on
    assert rows[1]["early_stop"] == info and rows[1]["sampler_gap"] == 0.2
    assert checkpoint.read_state_meta(env.run_dir / "resume")["step"] == 1  # the state after step 1
    saved = _adapter_tensors(env.run_dir / "resume" / "adapter")
    assert len(saved) == len(snapshot)  # the update was not applied: the weights of the step-2 start
    assert all(any(torch.equal(t, w) for w in snapshot.values()) for t in saved.values())
    meta = runmeta.read_run_meta(env.run_dir)["stages"]["phaseA"]
    assert meta["status"] == "stopped" and meta["early_stop"] == info
    assert not (env.run_dir / "rollouts" / "step_0001.parquet").exists()  # the stopped step wrote no rollouts
    # the guard needs neither train.stop_on_probe_rise nor a hash change
    assert env.cfg["train"]["stop_on_probe_rise"] is None
    assert train_opsd.config_hash(env.cfg) == train_opsd.config_hash({**env.cfg, "train": {
        **env.cfg["train"], "sampler_gap_stop": None}})


def test_the_rows_carry_rollout_hashes_groups_and_truncation_counts(env):
    env.cfg["train"].update(steps=2, eval_steps=[2])
    train_opsd.train(env.cfg)
    rows = read_rows(env.run_dir / "metrics.jsonl")
    for row in rows:
        table = _parquet(env.run_dir, row["rollout_step"]).to_pylist()
        assert row["rollout_sha"] == rollout.rollout_sha(table)  # recomputable from the parquet (scripts/crn_check.py)
        assert row["prompt_ids_sha"] == rollout.prompt_ids_sha(r["prompt_id"] for r in table)
        assert set(row["by_group"]) == {"gsm8k", "math_L3", "math_L4", "math_L5"}
        assert sum(g["n_rollouts"] for g in row["by_group"].values()) == 4
        # the fake engine cuts sample 0 short of max_new_tokens with finish_reason "length": a context truncation
        assert (row["n_truncated_output"], row["n_truncated_context"], row["n_empty"]) == (0, 2, 0)
    by_group = rows[0]["by_group"]
    table = _parquet(env.run_dir, 0).to_pylist()
    gsm = [r for r in table if r["source"] == "gsm8k"]
    assert by_group["gsm8k"]["n_rollouts"] == len(gsm)
    assert by_group["gsm8k"]["reward_minus_p0"] == pytest.approx(sum(r["reward"] - 0.5 for r in gsm) / len(gsm))
    assert by_group["gsm8k"]["token_mean_D"] == pytest.approx(sum(sum(r["D"]) for r in gsm) /
                                                              sum(len(r["D"]) for r in gsm), rel=1e-5)


def test_arms_with_one_seed_log_the_same_rollout_hashes(env):
    env.cfg["train"].update(steps=1, eval_steps=[1])
    shas = {}
    for arm in ("van", "sq"):
        env.cfg["train"]["arm"] = arm
        env.cfg["run_dir"] = str(env.tmp_path / arm)
        train_opsd.train(env.cfg)
        shas[arm] = read_rows(env.tmp_path / arm / "metrics.jsonl")[0]
    assert shas["van"]["rollout_sha"] == shas["sq"]["rollout_sha"]
    assert shas["van"]["prompt_ids_sha"] == shas["sq"]["prompt_ids_sha"]


def test_a_prompt_too_long_for_the_context_stops_before_generation(env):
    env.cfg["engine"]["max_model_len"] = env.cfg["sampling"]["max_new_tokens"] + 50  # the prompts are ~130 tokens
    with pytest.raises(rollout.ContextLengthError, match="max_model_len - max_new_tokens"):
        train_opsd.train(env.cfg)
    assert env.engines[0].calls == []  # nothing was generated


def _session(gpu="NVIDIA A100-SXM4-40GB", torch_version="2.14.0"):
    return {"python": "3.12.4", "packages": {"torch": torch_version, "vllm": "0.33.0", "transformers": "5.20.2",
                                             "peft": "0.22.0", "eval-anything_commit": "abc", "math-verify": "0.9.0"},
            "platform": {"gpu_name": gpu, "backend": "cuda"}}


def test_a_resume_in_another_environment_is_refused_unless_allowed_and_recorded(env, monkeypatch):
    sessions = {"now": _session()}
    monkeypatch.setattr(runmeta, "session_env", lambda: copy.deepcopy(sessions["now"]))
    env.cfg["train"].update(steps=2, eval_steps=[2])
    train_opsd.train(env.cfg)
    env.cfg["train"]["steps"] = 3
    for changed, match in ((_session(torch_version="2.15.0"), "torch: 2.14.0 -> 2.15.0"),
                           (_session(gpu="AMD Instinct MI300X"), "gpu_name: NVIDIA A100-SXM4-40GB -> AMD Instinct")):
        sessions["now"] = changed
        with pytest.raises(runmeta.EnvChangeError, match=match):
            train_opsd.train(env.cfg)
    assert [r["step"] for r in read_rows(env.run_dir / "metrics.jsonl")] == [1, 2]  # refused before anything ran
    train_opsd.train(env.cfg, allow_env_change=True)
    assert [r["step"] for r in read_rows(env.run_dir / "metrics.jsonl")] == [1, 2, 3]
    history = runmeta.read_run_meta(env.run_dir)["stages"]["phaseA"]["resume_history"]
    assert [h["start_step"] for h in history] == [0, 2]  # the refused attempts never started
    assert history[0]["env"] == _session() and history[0]["env_changes"] == []  # the first session is kept
    assert history[1]["allow_env_change"] is True and history[1]["env"]["platform"]["gpu_name"] == "AMD Instinct MI300X"
    assert history[1]["env_changes"] == ["gpu_name: NVIDIA A100-SXM4-40GB -> AMD Instinct MI300X"]
    sessions["now"] = _session()  # back on the first session's environment: no flag needed
    env.cfg["train"]["steps"] = 4
    train_opsd.train(env.cfg)
    assert runmeta.read_run_meta(env.run_dir)["stages"]["phaseA"]["resume_history"][-1]["env_changes"] == []
    assert train_opsd.build_parser().parse_args(["--allow_env_change"]).allow_env_change


def _probe_file(env, path: Path) -> Path:
    """A shared probe file in build_probe's format over three pool prompts, with the stub tokenizer."""
    from critic_handoff import prompts

    tok = StubChatTokenizer()
    rows = []
    for k, ex in enumerate(env.pool[:3]):
        teacher = prompts.teacher_messages(ex["question"], ex["solution"])
        rows.append({"prompt_id": ex["id"], "sample_idx": 0,
                     "student_prompt_ids": prompts.encode(prompts.student_messages(ex["question"]), tok),
                     "teacher_prompt_ids": prompts.encode(teacher, tok), "completion_token_ids": [60 + k, 61, 62, EOS],
                     "source": ex["source"], "level": ex["level"],
                     "teacher_prompt_ids_thinking": prompts.encode(teacher, tok, thinking=True)})
    manifest = {"prompt_ids": [r["prompt_id"] for r in rows], "seed": 0, "sample_idx": 0,
                "model_revision": env.cfg["model"]["revision"], "prompt_fingerprint": prompts.prompt_fingerprint()}
    load_script("build_probe").write(rows, manifest, path)
    return path


def test_probe64_D_is_logged_at_every_probe_and_matches_mean_kl_on_the_step_0_policy(env):
    env.cfg["train"].update(steps=3, probe_file=str(_probe_file(env, env.tmp_path / "probe64.parquet")))
    train_opsd.train(env.cfg)
    rows = read_rows(env.run_dir / "metrics.jsonl")
    assert [r["probe64_D"] is not None for r in rows] == [True, False, True]  # probe_every = 2: rows 1 and 3
    assert all("probe64_D" in r for r in rows) and rows[0]["probe_D"] is not None
    probe_rows, info = train_opsd.load_probe_file(env.cfg)
    model = train_opsd.build_policy(env.cfg, "cpu")  # the step-0 policy: the same seeded adapter, B = 0
    direct = train_opsd.mean_kl(model, train_opsd.probe_items(probe_rows, False), "probe_D",
                                micro_batch_tokens=env.cfg["train"]["micro_batch_tokens"],
                                chunk_size=env.cfg["train"]["chunk_size"])
    assert rows[0]["probe64_D"] == pytest.approx(direct, rel=1e-6)
    assert rows[0]["probe64_D"] != pytest.approx(rows[0]["probe_D"])  # another probe set than the run's own
    meta = runmeta.read_run_meta(env.run_dir)["stages"]["phaseA"]["phaseA"]
    assert meta["probe_file"]["sha256"] == info["sha256"] and meta["probe_file"]["n_prompts"] == 3


def test_a_probe_file_made_for_another_model_is_refused_before_anything_starts(env):
    path = _probe_file(env, env.tmp_path / "probe64.parquet")
    manifest_path = train_opsd.probe_manifest_path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_path.write_text(json.dumps({**manifest, "model_revision": "f" * 40}), encoding="utf-8")
    env.cfg["train"]["probe_file"] = str(path)
    with pytest.raises(train_opsd.ProbeFileError, match="model revision"):
        train_opsd.train(env.cfg)
    assert not env.engines and not (env.run_dir / "metrics.jsonl").exists()


def _record_pushes(monkeypatch, run_dir):
    seen = []

    def status():
        return runmeta.read_run_meta(run_dir)["stages"]["phaseA"]["status"]

    monkeypatch.setattr(train_opsd.Hub, "check", lambda self: None)
    monkeypatch.setattr(train_opsd.Hub, "push", lambda self, message, include_resume: seen.append(
        ("push", status())) or 0.0)
    monkeypatch.setattr(train_opsd.Hub, "push_meta", lambda self, message: seen.append(("push_meta", status())) or 0.0)
    return seen


def test_the_final_status_is_pushed_after_it_is_written(env, monkeypatch):
    seen = _record_pushes(monkeypatch, env.run_dir)
    train_opsd.train(env.cfg, hf_repo="me/runs")
    assert seen[-1] == ("push_meta", "done") and ("push", "running") in seen  # the steps' pushes said "running"

    seen.clear()  # a stop: the push after "stopped"
    env.cfg["train"].update(steps=4, sampler_gap_stop=0.05)
    with pytest.raises(train_opsd.EarlyStopped):
        train_opsd.train(env.cfg, hf_repo="me/runs")
    assert seen[-1] == ("push", "stopped")

    seen.clear()  # a failure: the push after "failed"
    env.cfg["train"]["sampler_gap_stop"] = None
    monkeypatch.setattr(train_opsd.Trainer, "step", lambda self, s: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        train_opsd.train(env.cfg, hf_repo="me/runs")
    assert seen[-1] == ("push", "failed")


def test_push_meta_uploads_run_meta_and_timing_only(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(train_opsd.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    train_opsd.Hub("me/runs", tmp_path, "phaseA/van-s0").push_meta("done")
    cmd = calls[0]
    assert cmd[2] == "push" and [cmd[i + 1] for i, a in enumerate(cmd) if a == "--include"] == ["run_meta.json",
                                                                                                "timing.json"]
    assert train_opsd.Hub(None, tmp_path, "x").push_meta("no repo") == 0.0 and len(calls) == 1
