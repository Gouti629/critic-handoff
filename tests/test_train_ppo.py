"""Phase B end to end on CPU: a real tiny Phase A trunk (train_opsd on conftest's fake vLLM engine and grader with a
tiny Qwen3) forked at K = 2, the critic pipeline's files for it (a sideways critic checkpoint, its LR selection, its
held-out targets at K and the per-prompt V(s_0) it recorded), then the branches and variants. No GPU, no network."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import fnmatch
import io
import json
import math
import shutil
import statistics
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pq = pytest.importorskip("pyarrow.parquet")

from conftest import (  # noqa: E402
    EOS,
    FakeEngine,
    FakeGradingPool,
    GitCheckout,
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
    ppo,
    prompts,
    rollout,
    runmeta,
    scoring,
    stats,
    train_critic,
    train_opsd,
    train_ppo,
)
from critic_handoff.config import ConfigError, derive_seed, load_config, resolve_path, revisions  # noqa: E402
from critic_handoff.critic import ValueModel  # noqa: E402
from critic_handoff.train_opsd import read_rows  # noqa: E402

K = 2  # the tiny trunk's fork step
LR = 0.01  # the sideways critic's "selected" LR


def make_pool(n=8):
    """Every prompt a different length (left padding when prompts share a micro-batch); the fake engine answers the
    number after "Q"."""
    return [{"id": f"gsm8k-train-{i}" if i % 2 else f"math-train-algebra-{i}", "source": "gsm8k" if i % 2 else "math",
             "level": None if i % 2 else 3 + i % 3, "question": f"Q{i}: what is {i}{'?' * (i + 1)}",
             "solution": f"Reasoning {i}. \\boxed{{{i}}}", "answer": str(i)} for i in range(n)]


POOL = make_pool()
# the critic pipeline's held-out prompts (data/heldout.json's critic_heldout), never in the pool, 2 samples each
HELDOUT = [{"id": f"math-train-algebra-{100 + i}" if i % 2 == 0 else f"gsm8k-train-{100 + i}",
            "source": "math" if i % 2 == 0 else "gsm8k", "level": 3 + i % 3 if i % 2 == 0 else None, "p_hat": 0.5}
           for i in range(6)]
HELDOUT_REWARDS = [(0, 0), (0, 1), (1, 1), (1, 0), (0, 0), (1, 1)]  # p_hat_K 0, 0.5, 1, 0.5, 0, 1
# their train-pool examples (the critic pipeline looked them up by id in data.load_train_pool), and the stored texts:
# graded by the fake grader (the last \boxed{} against the answer) they give exactly HELDOUT_REWARDS
HELDOUT_POOL = [{"id": rec["id"], "source": rec["source"], "level": rec["level"],
                 "question": f"Q{100 + i}: held out {'?' * (i + 2)}", "solution": f"Reasoning. \\boxed{{{100 + i}}}",
                 "answer": str(100 + i)} for i, rec in enumerate(HELDOUT)]


def heldout_text(i: int, reward: int) -> str:
    return f"so \\boxed{{{HELDOUT_POOL[i]['answer'] if reward else 'no'}}}"


EVAL_CONFIGS = [{"name": "math500", "dataset": "HuggingFaceH4/MATH-500"},
                {"name": "gsm8k", "dataset": "openai/gsm8k"}]


def patch_world(mp) -> SimpleNamespace:
    """In-process stand-ins for vLLM, the grader, the train pool, the model and the evals."""
    install_fake_vllm(mp)
    mp.setattr(grading, "GradingPool", FakeGradingPool)
    mp.setattr(FakeGradingPool, "instances", [])
    mp.setattr(data, "load_train_pool", lambda cfg: (copy.deepcopy(POOL + HELDOUT_POOL),
                                                     {"n_prompts": len(POOL) + len(HELDOUT_POOL), "fingerprint": "tp"}))
    mp.setattr(scoring, "load_model", lambda cfg, device: make_tiny_qwen3(vocab_size=256, max_position_embeddings=1024))
    engines, evals = [], []

    def make_llm(cfg, enable_lora=False):
        assert enable_lora
        engines.append(FakeEngine())
        return engines[-1]

    def eval_checkpoint(cfg, adapter_path=None, **kwargs):
        assert (Path(adapter_path) / "adapter_model.safetensors").is_file()
        names = [c["name"] for c in kwargs.get("eval_configs") or EVAL_CONFIGS]
        k = cfg["eval"]["samples_per_prompt"]
        evals.append({"adapter_path": Path(adapter_path), "sets": names, "samples_per_prompt": k, **kwargs})
        return {"results_path": None, "wall_seconds": 1.0, "dataset_revisions": {}, "grading": {"scorer_calls": 1},
                "summary": {n: {"metric": f"mean@{k}", "score": 0.5, "n": 2, "generation_seconds": 0.25}
                            for n in names}}

    mp.setattr(rollout, "make_llm", make_llm)
    mp.setattr(evaluation, "eval_checkpoint", eval_checkpoint)
    mp.setattr(evaluation, "load_eval_configs", lambda cfg, with_code=False: copy.deepcopy(EVAL_CONFIGS))
    return SimpleNamespace(engines=engines, evals=evals)


def write_inputs(files: Path, cfg) -> None:
    files.mkdir(parents=True, exist_ok=True)
    (files / "pool.jsonl").write_text("".join(json.dumps({"id": ex["id"], "source": ex["source"], "level": ex["level"],
                                                          "p_hat": 0.5}) + "\n" for ex in POOL), encoding="utf-8")
    (files / "heldout.json").write_text(json.dumps({"math500": [], "gsm8k_test": [], "critic_heldout": HELDOUT,
                                                    "revisions": revisions(cfg)}), encoding="utf-8")


def phase_a_settings(cfg, files: Path) -> None:
    """The tiny Phase A settings, the same for the trunk and for Phase B (whose config must continue them)."""
    cfg["filter"]["sequences_per_step"] = 4
    cfg["lora"].update(r=4, alpha=8)
    cfg["train"].update(steps=K, prompts_per_step=2, rollouts_per_prompt=2, lr=1.0e-3, warmup_steps=2,
                        micro_batch_tokens=700, chunk_size=4, checkpoint_every=2, fork_step=K, eval_steps=[K],
                        probe_every=2, probe_rollouts=2, probe_flat_step=2, top_tokens=5, top_tokens_context=3,
                        pool_file=str(files / "pool.jsonl"), heldout_file=str(files / "heldout.json"),
                        step0_eval=str(files / "none.json"), exclude_ids=[], sampler_gap_stop=None, probe_file=None)


def write_critic(critic_root: Path, cfg) -> Path:
    vm = ValueModel.create(make_tiny_qwen3(vocab_size=256, max_position_embeddings=1024), train_opsd.lora_config(cfg),
                           seed=7, head_bias=0.483)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for key, p in vm._state.items():
            if ".lora_B" in key:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
        vm.head.weight.copy_(torch.randn(vm.head.weight.shape, generator=g) * 0.2)
    window = critic_root / "van-s0" / "w0-1"
    ckpt = window / train_critic.lr_name(LR) / "checkpoints" / f"step_{K:04d}"
    vm.save(ckpt)
    runmeta.atomic_write_json(window / "selection.json", {"selected_lr": LR, "rule": "test", "run": "van-s0",
                                                         "window": [0, 1]})
    return ckpt


def heldout_path(critic_root: Path) -> Path:
    return critic_root / "van-s0" / f"heldout_p{K}.parquet"


def write_heldout_targets(critic_root: Path, trunk: Path, ckpt: Path) -> None:
    """What the critic pipeline writes for the trunk at K: heldout_p2.parquet (2 samples of each held-out prompt from
    the trunk's adapters/step_0002) and, for its selected critic, critic_eval_prompts.parquet (V(s_0) per prompt,
    computed on a model of its own)."""
    tok, rows = StubChatTokenizer(), []
    sha = rollout.adapter_sha256(trunk / "adapters" / f"step_{K:04d}")
    for i, (rec, rewards) in enumerate(zip(HELDOUT, HELDOUT_REWARDS)):
        s_ids = prompts.encode(prompts.student_messages(HELDOUT_POOL[i]["question"]), tok)
        for j, reward in enumerate(rewards):
            completion = [50 + i, 60 + j, 70, EOS]
            rows.append({"arm": "van", "seed": 0, "step": K, "prompt_id": rec["id"], "sample_idx": j,
                         "source": rec["source"], "level": rec["level"], "rollout_seed": 1000 + i,
                         "student_prompt_ids": s_ids, "completion_token_ids": completion,
                         "completion_len": len(completion), "finish_reason": "stop", "truncated": False,
                         "reward": reward, "grade_status": "ok", "text": heldout_text(i, reward), "temperature": 1.0,
                         "sampler_logprobs": [-0.5] * len(completion), "adapter_id": sha})
    train_opsd._write_parquet(rows, train_critic.heldout_schema(), heldout_path(critic_root))
    vm = ValueModel.from_dir(make_tiny_qwen3(vocab_size=256, max_position_embeddings=1024), ckpt)
    v0 = train_critic.predict_states(vm, [rows[2 * i]["student_prompt_ids"] for i in range(len(HELDOUT))],
                                     train_critic.TokenBudget(10**6, 1))
    train_opsd._write_parquet([{"prompt_id": rec["id"], "source": rec["source"], "level": rec["level"],
                                "p_hat_k": float(np.mean(rw)), "p_hat_base": 0.5, "v0": float(v)}
                               for rec, rw, v in zip(HELDOUT, HELDOUT_REWARDS, v0)],
                              train_critic.prompt_rows_schema(),
                              critic_root / "van-s0" / "w0-1" / train_critic.CRITIC_EVAL_PROMPTS)


@pytest.fixture(scope="module")
def trunk_template(tmp_path_factory):
    """runs/phaseA/van-s0, a real tiny Phase A run of K+1 steps (the fork state at K, and probe_D at rollout step K in
    its metrics), and runs/critic/van-s0, the critic pipeline's files for it; built once for the module."""
    root = tmp_path_factory.mktemp("template")
    with pytest.MonkeyPatch.context() as mp:
        checkout = GitCheckout(root / "git")
        mp.setattr(runmeta, "repo_root", lambda: checkout.root)
        patch_world(mp)
        cfg = load_config("configs/phaseA.yaml")
        write_inputs(root / "files", cfg)
        phase_a_settings(cfg, root / "files")
        cfg["train"]["steps"] = K + 1  # operational: its metrics row of rollout step K holds pi_K's probe_D
        cfg["run_dir"] = str(root / "runs" / "phaseA" / "van-s0")
        train_opsd.train(cfg)
        ckpt = write_critic(root / "runs" / "critic", cfg)
        write_heldout_targets(root / "runs" / "critic", root / "runs" / "phaseA" / "van-s0", ckpt)
        # the trunk continued, for comparing Phase B's batches with Phase A's
        cfg["train"].update(steps=K + 2, eval_steps=[])
        cfg["run_dir"] = str(root / "continued")
        world = patch_world(mp)
        train_opsd.train(cfg)
        continued_calls = list(world.engines[-1].calls)
    return SimpleNamespace(root=root, continued_calls=continued_calls)


@pytest.fixture
def world(trunk_template, tmp_path, monkeypatch, git_checkout):
    """A Phase B config on the copied trunk and critic files, the stand-ins, and a clean git checkout under test."""
    runs = tmp_path / "runs"
    for part in ("phaseA", "critic"):
        shutil.copytree(trunk_template.root / "runs" / part, runs / part)
    files = tmp_path / "files"
    shutil.copytree(trunk_template.root / "files", files)
    fakes = patch_world(monkeypatch)
    cfg = load_config("configs/phaseB.yaml")
    phase_a_settings(cfg, files)
    # the trunk ran from these paths: the pool file's location is not hashed (only its content, via the pool)
    cfg["train"].update(pool_file=str(trunk_template.root / "files" / "pool.jsonl"),
                        heldout_file=str(trunk_template.root / "files" / "heldout.json"))
    pb = cfg["phaseB"]
    pb.update(trunk_root=str(runs / "phaseA"), critic_root=str(runs / "critic"), out_root=str(runs / "phaseB"),
              pilot_root=str(runs / "phaseB_pilot"), fork_step=K, steps=2, ramp_steps=2, eval_every=2,
              eval_always=[], warmup_rollout_steps=[6, 7])
    pb["critic"].update(selection=str(runs / "critic" / "van-s0" / "w0-1" / "selection.json"), window=[0, 1],
                        micro_batch_tokens=700, min_micro_batch_tokens=8)
    ckpt = runs / "critic" / "van-s0" / "w0-1" / train_critic.lr_name(LR) / "checkpoints" / f"step_{K:04d}"
    return SimpleNamespace(cfg=cfg, runs=runs, ckpt=ckpt, fakes=fakes, tmp_path=tmp_path, monkeypatch=monkeypatch,
                           trunk=runs / "phaseA" / "van-s0", template=trunk_template, git=git_checkout)


def configure(world, branch, **pb) -> dict:
    """The world's config for ``branch``: b1 with the pre-registered ramp_steps (it runs only with 10), b2-b4 with the
    world's (2: alpha 0.5, then 1), then ``pb``."""
    cfg = copy.deepcopy(world.cfg)
    cfg["phaseB"]["branch"] = branch
    if branch == "b1":
        cfg["phaseB"]["ramp_steps"] = train_ppo.PRIMARY_RAMP_STEPS
    cfg["phaseB"].update(pb)
    return cfg


def train(world, branch, **pb):
    cfg = configure(world, branch, **pb)
    train_ppo.train(cfg)
    return train_ppo.run_dir_for(cfg), cfg


def run_path(world, branch, ramp=2, pilot=False) -> Path:
    name = "b1-van-s0" if branch == "b1" else f"{branch}-{'switch' if ramp == 1 else f'ramp{ramp}'}-van-s0"
    return world.runs / ("phaseB_pilot" if pilot else "phaseB") / name


def _tensors(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(path / "adapter_model.safetensors"))


def edit_safetensors(path: Path, change) -> None:
    """Rewrite a safetensors file with ``change(tensors)``, read from its bytes: Windows refuses to overwrite a file
    that load_file still has memory-mapped."""
    from safetensors.torch import load, save_file

    tensors = load(path.read_bytes())
    change(tensors)
    save_file(tensors, str(path))


def policy_params(model) -> dict:
    names = set(checkpoint.adapter_parameter_names(model, train_ppo.POLICY))
    return {n: p.detach().clone() for n, p in model.named_parameters() if n in names}


def phase_b_meta(run: Path) -> dict:
    return runmeta.read_run_meta(run)["stages"]["phaseB"]


def no_generation(world) -> bool:
    return all(not e.calls for e in world.fakes.engines)


# --------------------------------------------------------------------------------------- the four branches


@pytest.mark.parametrize("branch", ["b1", "b2", "b3", "b4"])
def test_each_branch_trains_two_steps_and_writes_every_output(world, branch, monkeypatch):
    calls = {"blended": 0, "critic": 0}
    real_blended, real_critic = ppo.blended_backward, train_critic.minibatch_backward

    def blended(*args, **kwargs):
        calls["blended"] += 1
        return real_blended(*args, **kwargs)

    def critic(*args, **kwargs):
        calls["critic"] += 1
        return real_critic(*args, **kwargs)

    monkeypatch.setattr(ppo, "blended_backward", blended)
    monkeypatch.setattr(train_critic, "minibatch_backward", critic)
    run, cfg = train(world, branch)
    assert run == run_path(world, branch)
    rows = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in rows] == [K + 1, K + 2] and [r["rollout_step"] for r in rows] == [K, K + 1]
    assert {r["branch"] for r in rows} == {branch} and {r["ramp"] for r in rows} == {None if branch == "b1" else
                                                                                       "ramp2"}
    # KL to pi_K at K (0: the fork's policy) and on probe steps only (probe_every 2: not K+1); the final policy's KL
    # in the last row
    assert rows[0]["kl_to_pi_K"] == 0.0 and rows[1]["kl_to_pi_K"] is None
    assert "final_kl_to_pi_K" not in rows[0] and rows[1]["final_kl_to_pi_K"] > 0 and rows[1]["final_kl_to_base"] > 0
    for row in rows:
        for key in ("reward_mean", "truncation_rate", "finished_accuracy", "mean_completion_len", "n_tokens",
                    "sampler_gap", "probe_D", "kl_to_base", "kl_to_pi_K", "entropy", "grad_norm_preclip", "lr",
                    "timings", "peak_gpu_mem_gb", "rollout_sha", "prompt_ids_sha", "by_group", "n_truncated_output",
                    "n_truncated_context", "n_empty", "adapter_id", "adapter_sha256", "micro_batch_tokens",
                    "rollouts_total"):
            assert key in row, key
    assert rows[0]["entropy"] > 0 and (rows[1]["entropy"] is None) is (branch == "b1")  # b1: on probe steps only
    assert rows[0]["probe_D"] is not None and rows[1]["probe_D"] is None  # probe_every = 2: policy step K
    # adapters/step_XXXX's sha256, recorded where it was saved (eval steps and the last one: K+2 only)
    assert rows[0]["adapter_sha256"] is None
    assert rows[1]["adapter_sha256"] == rollout.adapter_sha256(run / "adapters" / f"step_{K + 2:04d}")
    warmup = 8 if branch == "b3" else 0
    assert [r["rollouts_total"] for r in rows] == [warmup + 4, warmup + 8]  # B3 is charged for its warm-up
    table = pq.read_table(run / "rollouts" / f"step_{K:04d}.parquet")
    assert table.schema.names == train_ppo.rollout_schema().names
    first = table.to_pylist()
    assert len(first) == 4 and {r["branch"] for r in first} == {branch} and {r["step"] for r in first} == {K}
    for r in first:
        n = r["completion_len"]
        assert len(r["old_logprob"]) == len(r["D"]) == len(r["sampler_logprobs"]) == n
    meta = phase_b_meta(run)
    pbm = meta["phaseB"]
    assert meta["status"] == "done" and (pbm["branch"], pbm["seed"], pbm["trunk"]) == (branch, 0, "van-s0")
    assert pbm["name"] == run.name and pbm["ramp"] == (None if branch == "b1" else "ramp2")
    assert pbm["fork_adapter_sha256"] == rollout.adapter_sha256(world.trunk / "fork_step0002" / "adapter")
    assert meta["resume_history"][0]["env"]["python"] and pbm["config_hash"] == train_ppo.config_hash(cfg)
    # the anchors passed before any generation: pi_K's probe_D is the trunk's, to the last bit
    anchors = pbm["anchors"]
    assert anchors["ok"] and anchors["probe_D"]["measured"] == anchors["probe_D"]["recorded"]
    trunk_row = next(r for r in read_rows(world.trunk / "metrics.jsonl") if r["rollout_step"] == K)
    assert anchors["probe_D"]["recorded"] == trunk_row["probe_D"] and anchors["vllm_adapter"]["n_differences"] == 0
    rendering, grader = anchors["prompt_rendering"], anchors["grader"]  # anchors 4 and 5, b1 included
    assert rendering["ok"] and (rendering["n_checked"], rendering["n_heldout_prompts"]) == (6, 6)
    assert grader["ok"] and (grader["compared"], grader["skipped"], grader["n_differences"]) == (12, 0, 0)
    assert (anchors["sideways_critic"] is not None) is (branch == "b2")
    assert pbm["non_finite_guard"] is True  # recorded as a flag: the guard's threshold (inf) is never written to JSON
    for path in [*run.rglob("*.json"), *run.rglob("*.jsonl")]:
        assert "Infinity" not in path.read_text(encoding="utf-8"), path
    state = checkpoint.read_state_meta(run / "resume")
    assert state["step"] == K + 2 and state["branch"] == branch and state["fork_step"] == K and state["seed"] == 0
    assert state["ramp_steps"] == cfg["phaseB"]["ramp_steps"] and state["ramp"] == pbm["ramp"]
    assert state["fork_state_sha256"] == pbm["fork_state_sha256"] == train_ppo.fork_state_sha256(
        world.trunk / "fork_step0002")
    assert state["rollouts_total"] == warmup + 8 and state["config_hash"] == pbm["config_hash"]
    assert all((run / "resume" / p).is_file() for p in train_ppo.POLICY_PARTS)
    assert all((run / "resume" / p).is_file() for p in train_ppo.CRITIC_PARTS) is (branch != "b1")
    assert (run / "adapters" / f"step_{K + 2:04d}" / "adapter_model.safetensors").is_file()
    evals = [e["step"] for e in read_rows(run / "evals.jsonl")]
    timing = runmeta.read_json(run / "timing.json")["phaseB"]
    if branch == "b1":
        assert evals == [K, K + 2]  # pi_K's eval, once per seed: b1's
        assert [r["alpha"] for r in rows] == [None, None] and rows[0]["loss"] > 0
        assert [r["value"] for r in first] == [None] * 4 and first[0]["teacher_logprob_sampled"] is not None
        assert pbm["critic"] is None and not (run / "critic").exists()
        assert "critic_heldout_K" not in pbm and not (run / "critic_heldout_K.json").exists()
        assert calls == {"blended": 0, "critic": 0}  # OPSD only: no PPO term, no critic
        return
    # 2 steps x 2 epochs x 2 minibatches, and b3's warm-up: 2 steps x 2 minibatches
    assert calls["blended"] > 0 and calls["critic"] == 8 + (4 if branch == "b3" else 0)
    for row in rows:  # the critic before the step's updates, and its token budget
        assert row["critic_bias"] == pytest.approx(row["v0_mean"] - row["reward_mean"])
        assert (row["critic_micro_batch_tokens"], row["critic_oom_halvings"]) == (700, 0)
    assert evals == [K + 2]
    assert [r["alpha"] for r in rows] == [0.5, 1.0]  # ramp_steps 2: step K+1 -> 1/2, K+2 -> 1
    C = rows[0]["ramp_constant"]
    assert C["C_b"] == pytest.approx(statistics.median(C["ppo_grad_norms"]) / statistics.median(C["opsd_grad_norms"]))
    assert rows[0]["C_b"] == rows[1]["C_b"] == C["C_b"] == state["C_b"] and "ramp_constant" not in rows[1]
    assert pbm["ramp_constant"]["C_b"] == C["C_b"]  # run_meta
    assert rows[0]["loss_opsd"] > 0 and rows[1]["loss_opsd"] is None  # the teacher only while alpha < 1
    assert rows[0]["grad_norm_ppo_mb0"] == C["ppo_grad_norms"][0] and rows[1]["grad_norm_ppo_mb0"] is None
    assert rows[0]["rho_dev_mean"] == 0.0 and rows[0]["rho_dev_max"] == 0.0  # the old log-probs' own micro-batches
    assert all(r["n_updates"] == 4 and r["n_critic_updates"] == 4 for r in rows)  # 2 epochs x 2 minibatches
    assert all(r["value_loss"] > 0 and len(r["online_ev_by_minibatch"]) == 2 for r in rows)
    assert all(len(r["value"]) == len(r["advantage"]) == r["completion_len"] for r in first)
    second = pq.read_table(run / "rollouts" / f"step_{K + 1:04d}.parquet").to_pylist()
    assert [r["D"] for r in second] == [None] * 4 and {r["alpha"] for r in second} == {1.0}
    assert (run / "critic" / f"step_{K + 2:04d}" / "value_head.safetensors").is_file()
    assert pbm["critic"]["lr"] == LR and pbm["critic"]["source"] == ("sideways" if branch == "b2" else "fresh")
    # H2, before the first update: in run_meta, its files and the first metrics row only
    h2 = json.loads((run / "critic_heldout_K.json").read_text(encoding="utf-8"))
    assert pbm["critic_heldout_K"] == h2 == rows[0]["critic_heldout_K"] and "critic_heldout_K" not in rows[1]
    assert (h2["n_prompts"], h2["n_samples"], h2["critic"]) == (6, 2, pbm["critic"]["source"])
    if branch == "b2":
        assert pbm["critic"]["sha256"] is not None
        assert anchors["sideways_critic"]["ok"] and anchors["sideways_critic"]["max_abs_diff"] < 1e-5
    if branch == "b4":  # a fresh critic: V = 0.483 everywhere, no variance explained
        assert h2["v0_mean"] == pytest.approx(0.483) and h2["ev"] == pytest.approx(0.0, abs=1e-12)
    if branch == "b3":
        assert sorted(p.name for p in (run / "warmup").glob("*.parquet")) == ["step_0006.parquet", "step_0007.parquet"]
        assert [r["rollout_step"] for r in read_rows(run / "warmup" / "metrics.jsonl")] == [6, 7]
        assert (timing["warmup_rollouts"], timing["total_rollouts"]) == (8, 16)
        assert h2["after_warmup"] is True
    else:
        assert not (run / "warmup").exists() and timing["total_rollouts"] == 8


def test_the_batches_of_steps_K_on_are_the_ones_phase_a_would_have_sampled(world):
    run, cfg = train(world, "b2")
    calls = world.fakes.engines[0].calls
    ids = sorted(ex["id"] for ex in POOL)
    schedule = train_opsd.PromptSchedule(ids, 0, 2)
    assert [c["seeds"] for c in calls] == [[train_opsd.rollout_seed(0, s, i) for i in schedule.step_ids(s)]
                                           for s in (K, K + 1)]
    continued = world.template.continued_calls  # the trunk run on to step K+2
    assert [c["seeds"] for c in calls] == [c["seeds"] for c in continued[K:K + 2]]
    assert [c["prompts"] for c in calls] == [c["prompts"] for c in continued[K:K + 2]]
    phase_a = pq.read_table(world.template.root / "continued" / "rollouts" / f"step_{K:04d}.parquet").to_pylist()
    first = read_rows(run / "metrics.jsonl")[0]
    assert first["rollout_sha"] == rollout.rollout_sha(phase_a)  # pi_K samples the trunk's own step-K batch


def test_the_four_branches_of_a_seed_share_their_first_batch(world):
    shas, adapters = {}, {}
    for branch in ("b1", "b2", "b3", "b4"):
        run, _ = train(world, branch, steps=1)
        first = read_rows(run / "metrics.jsonl")[0]
        shas[branch], adapters[branch] = first["rollout_sha"], first["adapter_id"]
    assert len(set(shas.values())) == 1
    fork = rollout.adapter_sha256(world.trunk / "fork_step0002" / "adapter")
    assert set(adapters.values()) == {fork}  # every branch's vLLM sampled with exactly the fork's adapter file


# ------------------------------------------------------------------------------- names and the two variants


def test_run_names_and_folders_of_every_branch_variant_and_trunk():
    names = set()
    for config, variant in (("configs/phaseB.yaml", "ramp10"), ("configs/phaseB_switch.yaml", "switch")):
        for thinking in (False, True):
            for seed in (0, 1, 2):
                for branch in train_ppo.BRANCHES:
                    cfg = load_config(config, [f"phaseB.branch={branch}", f"train.seed={seed}",
                                               f"train.teacher_thinking={str(thinking).lower()}"])
                    if branch == "b1" and variant == "switch":  # b1 has no ramp: never under the switch config
                        with pytest.raises(ConfigError, match="b1 has no ramp"):
                            train_ppo.validate_config(cfg)
                        continue
                    train_ppo.validate_config(cfg)
                    trunk = f"van-tthink-s{seed}" if thinking else f"van-s{seed}"
                    name = f"b1-{trunk}" if branch == "b1" else f"{branch}-{variant}-{trunk}"
                    assert (train_ppo.trunk_name(cfg), train_ppo.run_name(cfg)) == (trunk, name)
                    assert train_ppo.variant(cfg) == (None if branch == "b1" else variant)
                    assert train_ppo.run_dir_for(cfg) == resolve_path(f"runs/phaseB/{name}")
                    assert train_ppo.run_dir_for(cfg, pilot=True) == resolve_path(f"runs/phaseB_pilot/{name}")
                    names.add(name)
    assert len(names) == 2 * 3 * (4 + 3)  # every branch x variant x trunk has a folder (and Hub path) of its own
    assert {"b1-van-s0", "b2-ramp10-van-s0", "b2-switch-van-s0", "b4-ramp10-van-tthink-s0"} <= names
    other = load_config("configs/phaseB.yaml", ["phaseB.branch=b2", "phaseB.ramp_steps=3"])
    assert train_ppo.run_name(other) == "b2-ramp3-van-s0"
    with pytest.raises(SystemExit) as refused:  # on the command line: a refusal, exit 2
        train_ppo.main(["--config", "configs/phaseB_switch.yaml", "--branch", "b1", "--seed", "0"])
    assert refused.value.code == 2


def test_a_variant_never_writes_into_another_variants_run_dir(world):
    ramp, _ = train(world, "b2", steps=1)
    switch = configure(world, "b2", ramp_steps=1, steps=1)
    assert train_ppo.run_dir_for(switch) == run_path(world, "b2", ramp=1) != ramp
    switch["run_dir"] = str(ramp)  # forced into the ramp run's folder
    with pytest.raises(train_opsd.ResumeError, match=r"holds Phase B branch b2 \(ramp_steps 2\).*ramp_steps 1"):
        train_ppo.train(switch)
    assert [r["step"] for r in read_rows(ramp / "metrics.jsonl")] == [K + 1]  # untouched


@pytest.mark.parametrize("branch", ["b2", "b4"])
def test_the_switch_updates_with_alpha_1_from_the_first_step_without_c_b_or_the_teacher(world, monkeypatch, branch):
    seen = {"updating": False, "teacher_forwards": 0, "alphas": [], "teacher_logits": []}
    real_backward, real_disabled, real_blended = train_ppo.PhaseB.policy_backward, train_opsd.adapters_disabled, \
        ppo.blended_backward

    def policy_backward(self, mb, **kwargs):  # every update's forwards (the teacher's would be here)
        seen["updating"] = True
        try:
            return real_backward(self, mb, **kwargs)
        finally:
            seen["updating"] = False

    @contextlib.contextmanager
    def adapters_disabled(model):  # an adapters-off forward: the teacher (or the probes' base)
        seen["teacher_forwards"] += seen["updating"]
        with real_disabled(model):
            yield

    def blended(*args, **kwargs):
        seen["alphas"].append(kwargs["alpha"])
        seen["teacher_logits"].append(kwargs.get("teacher_logits"))
        return real_blended(*args, **kwargs)

    def never(*args, **kwargs):
        raise AssertionError("the switch measures neither C_b nor the term norms")

    monkeypatch.setattr(train_ppo.PhaseB, "policy_backward", policy_backward)
    monkeypatch.setattr(train_opsd, "adapters_disabled", adapters_disabled)
    monkeypatch.setattr(ppo, "blended_backward", blended)
    monkeypatch.setattr(train_ppo.PhaseB, "measure_ramp_constant", never)
    monkeypatch.setattr(train_ppo.PhaseB, "term_norm", never)
    run, cfg = train(world, branch, ramp_steps=1)
    assert run == run_path(world, branch, ramp=1) and run.name == f"{branch}-switch-van-s0"
    rows = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in rows] == [K + 1, K + 2]
    assert [r["alpha"] for r in rows] == [1.0, 1.0] and {r["ramp"] for r in rows} == {"switch"}
    assert set(seen["alphas"]) == {1.0} and seen["teacher_logits"] == [None] * len(seen["alphas"])
    assert seen["teacher_forwards"] == 0  # no adapters-off forward in any update
    for row in rows:
        assert row["C_b"] is None and "ramp_constant" not in row and row["loss_opsd"] is None
        assert row["grad_norm_ppo_mb0"] is None and row["timings"]["teacher"] == 0.0
        assert row["timings"]["ramp_constant"] == 0.0 and row["n_updates"] == 4
    assert {r["alpha"] for r in pq.read_table(run / "rollouts" / f"step_{K:04d}.parquet").to_pylist()} == {1.0}
    state = checkpoint.read_state_meta(run / "resume")
    assert (state["C_b"], state["ramp"], state["ramp_steps"]) == (None, "switch", 1)
    pbm = phase_b_meta(run)["phaseB"]
    assert (pbm["ramp"], pbm["ramp_steps"], pbm["ramp_constant"]) == ("switch", 1, None)
    assert pbm["anchors"]["ok"] and rows[0]["critic_heldout_K"] == pbm["critic_heldout_K"]


# ----------------------------------------------------------------------------------------- the ramp constant


def test_c_b_is_measured_once_on_the_first_batch_without_changing_any_parameter(world, monkeypatch):
    seen = {"calls": 0}
    real = train_ppo.PhaseB.measure_ramp_constant

    def measure(self, items, groups):
        seen["calls"] += 1
        before = policy_params(self.model)
        out = real(self, items, groups)
        after = policy_params(self.model)
        seen["unchanged"] = before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
        seen["grads"] = [p.grad for p in self.params]
        return out

    monkeypatch.setattr(train_ppo.PhaseB, "measure_ramp_constant", measure)
    run, _ = train(world, "b4")
    assert seen["calls"] == 1 and seen["unchanged"] and all(g is None for g in seen["grads"])  # no update, no residue
    rows = read_rows(run / "metrics.jsonl")
    C = rows[0]["ramp_constant"]
    assert len(C["ppo_grad_norms"]) == len(C["opsd_grad_norms"]) == 2  # one per minibatch of the first epoch
    assert C["C_b"] == ppo.ramp_constant(C["ppo_grad_norms"], C["opsd_grad_norms"])


def test_a_resume_mid_ramp_reproduces_the_next_step_with_the_same_alpha_and_c_b(world, monkeypatch):
    real_step = train_ppo.PhaseB.ppo_step

    def crash_at_second_step(self, s):
        if s == K + 1:
            raise RuntimeError("simulated crash")
        return real_step(self, s)

    monkeypatch.setattr(train_ppo.PhaseB, "ppo_step", crash_at_second_step)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train(world, "b2", ramp_steps=3)
    run = run_path(world, "b2", ramp=3)
    assert checkpoint.read_state_meta(run / "resume")["step"] == K + 1  # saved after the first update (C_b)
    measured = {"n": 0, "anchors": 0, "h2": 0}
    real_measure, real_anchors, real_h2 = (train_ppo.PhaseB.measure_ramp_constant, train_ppo.PhaseB.check_anchors,
                                           train_ppo.PhaseB.measure_heldout_K)

    def counting(self, items, groups):
        measured["n"] += 1
        return real_measure(self, items, groups)

    monkeypatch.setattr(train_ppo.PhaseB, "ppo_step", real_step)
    monkeypatch.setattr(train_ppo.PhaseB, "measure_ramp_constant", counting)
    monkeypatch.setattr(train_ppo.PhaseB, "check_anchors", lambda self: measured.__setitem__("anchors", 1))
    monkeypatch.setattr(train_ppo.PhaseB, "measure_heldout_K", lambda self: measured.__setitem__("h2", 1))
    first = phase_b_meta(run)["phaseB"]
    train(world, "b2", ramp_steps=3)
    assert measured == {"n": 0, "anchors": 0, "h2": 0}  # the resume reuses C_b and skips the start's checks
    meta = phase_b_meta(run)["phaseB"]
    assert meta["anchors"] == first["anchors"] and meta["critic_heldout_K"] == first["critic_heldout_K"]  # kept
    resumed = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in resumed] == [K + 1, K + 2]
    assert meta["start_step"] == K + 1

    world.cfg["run_dir"] = str(world.tmp_path / "straight")  # the same run without the crash
    monkeypatch.setattr(train_ppo.PhaseB, "check_anchors", real_anchors)
    monkeypatch.setattr(train_ppo.PhaseB, "measure_heldout_K", real_h2)
    train(world, "b2", ramp_steps=3)
    straight = read_rows(world.tmp_path / "straight" / "metrics.jsonl")
    assert resumed[1]["alpha"] == straight[1]["alpha"] == pytest.approx(2 / 3)  # still in the ramp
    assert resumed[1]["C_b"] == straight[1]["C_b"] == straight[0]["ramp_constant"]["C_b"]
    for key in ("loss_ppo", "loss_opsd", "value_loss", "grad_norm_preclip", "final_kl_to_pi_K", "final_kl_to_base",
                "reward_mean", "clip_frac", "entropy"):
        assert resumed[1][key] == pytest.approx(straight[1][key], rel=1e-6), key
    a, b = _tensors(run / "adapters" / f"step_{K + 2:04d}"), _tensors(world.tmp_path / "straight" / "adapters" /
                                                                       f"step_{K + 2:04d}")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------------- the PPO step's inputs


def _key(it):
    return it["prompt_id"], it["sample_idx"]


def test_old_log_probs_values_and_advantages_stay_fixed_for_both_epochs_and_the_critic_trains_on_R(world,
                                                                                                    monkeypatch):
    seen = {"step": None, "fixed": {}, "uses": [], "whiten": [], "targets": []}
    real_ref, real_values, real_backward = (train_ppo.PhaseB.reference_pass, train_ppo.PhaseB.value_pass,
                                            train_ppo.PhaseB.policy_backward)
    real_step, real_whiten, real_loss = train_ppo.PhaseB.ppo_step, ppo.whiten, losses.value_loss

    def ppo_step(self, s):
        seen["step"] = s
        return real_step(self, s)

    def reference_pass(self, items, groups, *, old_logprobs, kl):
        out = real_ref(self, items, groups, old_logprobs=old_logprobs, kl=kl)
        for it in items if old_logprobs else ():  # the step's pass, not the final policy's KL
            seen["fixed"][(seen["step"], *_key(it))] = {"old_logprob": it["old_logprob"].copy(),
                                                        "reward": float(it["reward"])}
        return out

    def value_pass(self, items):
        real_values(self, items)
        for it in items:
            seen["fixed"][(seen["step"], *_key(it))]["value"] = it["value"].copy()

    def policy_backward(self, mb, **kwargs):
        for it in mb:  # what each use of the minibatch reads: C_b's norms, both epochs' updates
            seen["uses"].append(((seen["step"], *_key(it)), {k: it[k].copy() for k in ("old_logprob", "value",
                                                                                      "advantage")}))
        return real_backward(self, mb, **kwargs)

    def whiten(adv, mask, eps=1e-8):
        seen["whiten"].append((seen["step"], int(mask.sum())))
        return real_whiten(adv, mask, eps=eps)

    def value_loss(values, mask, returns):
        seen["targets"].append((seen["step"], returns.detach().clone()))
        return real_loss(values, mask, returns)

    for name, fn in (("ppo_step", ppo_step), ("reference_pass", reference_pass), ("value_pass", value_pass),
                     ("policy_backward", policy_backward)):
        monkeypatch.setattr(train_ppo.PhaseB, name, fn)
    monkeypatch.setattr(ppo, "whiten", whiten)
    monkeypatch.setattr(losses, "value_loss", value_loss)
    run, _ = train(world, "b2")
    rows = read_rows(run / "metrics.jsonl")
    uses: dict = {}
    for key, arrays in seen["uses"]:
        uses.setdefault(key, []).append(arrays)
    assert set(uses) == set(seen["fixed"]) and all(len(u) >= 2 for u in uses.values())  # both epochs, every rollout
    for key, arrays in uses.items():
        first = arrays[0]
        for other in arrays[1:]:  # never recomputed between minibatches or epochs
            assert all(np.array_equal(first[k], other[k]) for k in first), key
        assert np.array_equal(first["old_logprob"], seen["fixed"][key]["old_logprob"])  # the no-grad pass's
        assert np.array_equal(first["value"], seen["fixed"][key]["value"])  # V before any critic update
    assert seen["whiten"] == [(r["rollout_step"], r["n_tokens"]) for r in rows]  # once per batch, over all of it
    for row in rows:  # the critic's targets: every rollout's R (per rollout, broadcast), once per epoch
        s = row["rollout_step"]
        assert all(t.dim() == 1 for step, t in seen["targets"] if step == s)
        targets = sorted(float(x) for step, t in seen["targets"] if step == s for x in t)
        rewards = [v["reward"] for k, v in seen["fixed"].items() if k[0] == s] * 2
        assert targets == sorted(rewards)
        advantages = np.concatenate([u[0]["advantage"] for k, u in uses.items() if k[0] == s])
        assert not set(np.unique(advantages)) <= {0.0, 1.0}  # whitened: never what the critic is trained on


def test_each_rollouts_reward_sits_on_its_last_token_eos_ended_or_truncated(world, monkeypatch):
    seen = []
    real = train_ppo.PhaseB.advantages

    def advantages(self, items):
        out = real(self, items)
        seen.append([{k: copy.deepcopy(it[k]) for k in ("value", "advantage", "reward", "finish_reason",
                                                         "completion_token_ids")} for it in items])
        return out

    monkeypatch.setattr(train_ppo.PhaseB, "advantages", advantages)
    train(world, "b2", steps=1)
    items = seen[0]
    assert {it["finish_reason"] for it in items} == {"stop", "length"}  # EOS-ended and truncated completions
    assert any(it["completion_token_ids"][-1] == EOS for it in items)
    assert len({len(it["completion_token_ids"]) for it in items}) > 1  # right padding in the batch's tensors
    lam, raw = world.cfg["phaseB"]["ppo"]["lambda_actor"], []
    for it in items:  # the reference, per rollout without padding: R at the last token only, V = 0 after it
        V = np.asarray(it["value"], dtype=np.float64)
        G, g_next, v_next = np.zeros(len(V)), 0.0, 0.0
        for t in reversed(range(len(V))):
            G[t] = (it["reward"] if t == len(V) - 1 else 0.0) + (1 - lam) * v_next + lam * g_next
            g_next, v_next = G[t], V[t]
        raw.append(G - V)
    flat = np.concatenate(raw)
    white = (flat - flat.mean()) / np.sqrt(flat.var() + 1e-8)  # over the whole batch's valid tokens
    np.testing.assert_allclose(np.concatenate([it["advantage"] for it in items]), white, rtol=1e-5, atol=1e-5)


def test_padding_and_nans_at_padded_positions_change_nothing(world, monkeypatch):
    """All four rollouts of a step in one minibatch and one micro-batch: prompts of different lengths (left padding)
    and completions of different lengths (right padding). The old log-probs match each rollout scored alone, and NaN
    logits and values at every padded position leave the run bit-identical, the entropy and the anchors included."""
    world.cfg["train"]["micro_batch_tokens"] = 2000  # operational
    ppo_cfg = {**world.cfg["phaseB"]["ppo"], "minibatches": 1}
    alone, shapes = [], []
    real_ref = train_ppo.PhaseB.reference_pass

    def reference_pass(self, items, groups, *, old_logprobs, kl):
        out = real_ref(self, items, groups, old_logprobs=old_logprobs, kl=kl)
        if old_logprobs and not alone:  # policy step K: each rollout alone, no padding
            for it in items:
                logits, _ = train_opsd.policy_logits(self.model, [it["student_prompt_ids"]],
                                                     [it["completion_token_ids"]], adapter=True, grad=False)
                lp = ppo.token_logprobs(logits, scoring.completion_targets([it["completion_token_ids"]]))
                alone.append((it["old_logprob"].copy(), lp[0].float().numpy()))
        return out

    monkeypatch.setattr(train_ppo.PhaseB, "reference_pass", reference_pass)
    clean, _ = train(world, "b4", ppo=ppo_cfg)
    for batched, single in alone:
        np.testing.assert_allclose(batched, single, rtol=0, atol=1e-5)

    real_logits, real_values = scoring.completion_logits, ValueModel._values
    nan = float("nan")

    def poisoned_logits(model, prompt_ids, completions):
        logits, mask = real_logits(model, prompt_ids, completions)
        shapes.append((len({len(p) for p in prompt_ids}), len({len(c) for c in completions})))
        return torch.where(mask.unsqueeze(-1), logits, torch.full((), nan, dtype=logits.dtype)), mask

    def poisoned_values(self, prompt_ids, completions, *, grad):
        V, mask = real_values(self, prompt_ids, completions, grad=grad)
        return torch.where(mask, V, torch.full((), nan, dtype=V.dtype)), mask

    monkeypatch.setattr(scoring, "completion_logits", poisoned_logits)
    monkeypatch.setattr(ValueModel, "_values", poisoned_values)
    world.cfg["run_dir"] = str(world.tmp_path / "poisoned")
    poisoned, _ = train(world, "b4", ppo=ppo_cfg)
    assert any(p > 1 and c > 1 for p, c in shapes)  # left- and right-padded micro-batches were scored
    a, b = read_rows(clean / "metrics.jsonl"), read_rows(poisoned / "metrics.jsonl")
    for key in ("loss_ppo", "loss_opsd", "value_loss", "grad_norms_preclip", "critic_grad_norms", "kl_to_pi_K",
                "entropy", "probe_D", "kl_to_base", "clip_frac", "approx_kl", "rho_dev_mean", "C_b", "adv_mean_raw",
                "online_pre_update_token_mse", "final_kl_to_pi_K", "final_kl_to_base"):
        assert [r.get(key) for r in a] == [r.get(key) for r in b], key
    assert phase_b_meta(clean)["phaseB"]["anchors"]["probe_D"]["measured"] == \
        phase_b_meta(poisoned)["phaseB"]["anchors"]["probe_D"]["measured"]
    for sub in (f"adapters/step_{K + 2:04d}", f"critic/step_{K + 2:04d}"):
        x, y = _tensors(clean / sub), _tensors(poisoned / sub)
        assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x), sub


def test_entropy_is_the_policys_token_mean_entropy_against_a_float64_reference(world, monkeypatch):
    seen = []
    real = train_ppo.PhaseB.reference_pass

    def reference_pass(self, items, groups, *, old_logprobs, kl):
        out = real(self, items, groups, old_logprobs=old_logprobs, kl=kl)
        total, n = 0.0, 0
        for it in items:  # each rollout alone, float64 softmax of the same policy
            logits, mask = train_opsd.policy_logits(self.model, [it["student_prompt_ids"]],
                                                    [it["completion_token_ids"]], adapter=True, grad=False)
            logp = torch.log_softmax(logits.double(), dim=-1)
            H = -(logp.exp() * logp).sum(-1)[mask]
            total, n = total + float(H.sum()), n + int(mask.sum())
        seen.append((out["entropy"], total / n))
        return out

    monkeypatch.setattr(train_ppo.PhaseB, "reference_pass", reference_pass)
    for branch, logged in (("b1", 1), ("b4", 2)):  # b1's reference pass computes it too, on probe steps only
        seen.clear()
        run, _ = train(world, branch)
        rows = read_rows(run / "metrics.jsonl")
        assert len(seen) == logged + 1  # the steps' passes, then the final policy's KL pass
        assert [r["entropy"] for r in rows] == [got for got, _ in seen[:logged]] + [None] * (2 - logged)
        for got, reference in seen:
            assert got == pytest.approx(reference, rel=1e-6)
        assert seen[0][0] != seen[-1][0]  # the final policy's


@pytest.mark.parametrize("branch", ["b1", "b2"])
def test_kl_to_pi_K_is_computed_at_K_and_on_probe_steps_only(world, monkeypatch, branch):
    """3 steps, probe_every 2: the pi_K forward at rollout steps K (2: the fork check) and 4 (a probe step), not 3,
    and once more after the last update (the final policy's KL)."""
    seen = {"where": None, "switches": [], "fork_checks": []}
    real_with, real_finish, real_check = train_ppo.with_adapter, train_ppo.PhaseB.finish, train_ppo.PhaseB.check_fork
    step_name_ = "b1_step" if branch == "b1" else "ppo_step"
    real_step = getattr(train_ppo.PhaseB, step_name_)

    @contextlib.contextmanager
    def with_adapter(model, name):
        if name == train_ppo.REF:
            seen["switches"].append(seen["where"])
        with real_with(model, name):
            yield

    def step(self, s):
        seen["where"] = s
        return real_step(self, s)

    def finish(self, s, *args, **kwargs):
        seen["where"] = ("finish", s)
        return real_finish(self, s, *args, **kwargs)

    def check_fork(self, kl):
        seen["fork_checks"].append(kl)
        return real_check(self, kl)

    monkeypatch.setattr(train_ppo, "with_adapter", with_adapter)
    monkeypatch.setattr(train_ppo.PhaseB, step_name_, step)
    monkeypatch.setattr(train_ppo.PhaseB, "finish", finish)
    monkeypatch.setattr(train_ppo.PhaseB, "check_fork", check_fork)
    run, _ = train(world, branch, steps=3)
    assert set(seen["switches"]) == {K, K + 2, ("finish", K + 2)}  # never at rollout step K+1
    assert seen["fork_checks"] == [0.0]  # the fork check still runs at K
    rows = read_rows(run / "metrics.jsonl")
    kl = [r["kl_to_pi_K"] for r in rows]
    assert kl[0] == 0.0 and kl[1] is None and kl[2] > 0
    assert [r["entropy"] is None for r in rows] == ([False, True, False] if branch == "b1" else [False] * 3)
    assert [("final_kl_to_pi_K" in r, "final_kl_to_base" in r) for r in rows] == [(False, False)] * 2 + [(True, True)]


def test_fresh_critics_start_from_the_critic_pipelines_initialization(world):
    """B3 and B4's fresh critic, added next to "default" and "pi_K", equals the one train_critic builds for the
    sideways critic (a plain base, derive_seed(trunk seed, "critic", LR), head bias 0.483): B2-B4 share the init."""
    cfg = copy.deepcopy(world.cfg)
    cfg["phaseB"]["branch"] = "b4"
    inputs = train_ppo.gather_inputs(cfg)
    assert inputs.critic_seed == train_critic.lr_seed(0, LR) == derive_seed(0, "critic", LR)
    _, vm = train_ppo.build_model(cfg, inputs, "cpu")
    critic_cfg = {**cfg, "critic": load_config("configs/critic.yaml")["critic"]}
    ref = train_critic.build_value_model(critic_cfg, inputs.critic_seed)
    assert sorted(vm._state) == sorted(ref._state)
    assert all(torch.equal(vm._state[k], ref._state[k]) for k in ref._state)
    assert torch.equal(vm.head.weight, ref.head.weight) and torch.equal(vm.head.bias, ref.head.bias)
    assert vm.head.bias.item() == pytest.approx(0.483) and not vm.head.weight.any()


# --------------------------------------------------------------------------------------------- the warm-up


def test_b3_warms_up_for_exactly_ten_batches_on_their_steps_and_never_changes_the_policy(world, monkeypatch):
    seen = {}
    real = train_ppo.PhaseB.warmup

    def warmup(self):
        seen["policy"], seen["critic"] = policy_params(self.model), [p.detach().clone() for p in self.vm.parameters()]
        real(self)
        after = policy_params(self.model)
        seen["policy_unchanged"] = all(torch.equal(seen["policy"][k], after[k]) for k in after)
        seen["critic_moved"] = any(not torch.equal(a, p) for a, p in zip(seen["critic"], self.vm.parameters()))
        seen["critic_updates"] = self.critic_scheduler.last_epoch

    monkeypatch.setattr(train_ppo.PhaseB, "warmup", warmup)
    steps = list(range(6, 16))  # 10 warm-up batches, as configs/phaseB.yaml's [100, 109]
    run, _ = train(world, "b3", steps=1, warmup_rollout_steps=[6, 15])
    assert seen["policy_unchanged"] and seen["critic_moved"]
    assert seen["critic_updates"] == 20  # 10 warm-up steps x 2 prompt-grouped minibatches: the critic's warmup counts
    calls = world.fakes.engines[0].calls
    assert len(calls) == 10 + 1  # the warm-up's batches, then policy step K+1's
    schedule = train_opsd.PromptSchedule(sorted(ex["id"] for ex in POOL), 0, 2)
    assert [c["seeds"] for c in calls[:10]] == [[train_opsd.rollout_seed(0, s, i) for i in schedule.step_ids(s)]
                                                for s in steps]  # the warm-up steps' prompts and seeds
    assert len({c["lora_id"] for c in calls}) == 1  # pi_K samples the warm-up and the first batch
    assert sorted(p.name for p in (run / "warmup").glob("*.parquet")) == [f"step_{s:04d}.parquet" for s in steps]
    for s in steps:
        rows = pq.read_table(run / "warmup" / f"step_{s:04d}.parquet").to_pylist()
        assert len(rows) == 4 and {r["prompt_id"] for r in rows} == set(schedule.step_ids(s))
        assert {r["branch"] for r in rows} == {"b3"} and {r["step"] for r in rows} == {s}
    warm = read_rows(run / "warmup" / "metrics.jsonl")
    assert [r["rollout_step"] for r in warm] == steps and [r["rollouts_total"] for r in warm] == list(range(4, 44, 4))
    assert all(r["prompt_ids_sha"] == rollout.prompt_ids_sha(schedule.step_ids(s)) for r, s in zip(warm, steps))
    timing = runmeta.read_json(run / "timing.json")["phaseB"]
    assert (timing["warmup_rollouts"], timing["total_rollouts"]) == (40, 44)  # 10 x 2 x 2, then one step of 4
    assert checkpoint.read_state_meta(run / "resume")["warmup_done"] is True
    b4, _ = train(world, "b4", steps=1)  # no warm-up for the cold critic
    assert not (b4 / "warmup").exists() and runmeta.read_json(b4 / "timing.json")["phaseB"]["warmup_rollouts"] == 0


# ------------------------------------------------------------------------------ one model, three adapters


def test_policy_and_critic_updates_never_touch_each_other(world):
    inputs = train_ppo.gather_inputs({**world.cfg, "phaseB": {**world.cfg["phaseB"], "branch": "b2"}})
    model, vm = train_ppo.build_model({**world.cfg, "phaseB": {**world.cfg["phaseB"], "branch": "b2"}}, inputs, "cpu")
    policy = train_ppo.adapter_parameters(model, train_ppo.POLICY)
    ref = train_ppo.adapter_parameters(model, train_ppo.REF)
    critic = vm.parameters()
    base = [p for n, p in model.named_parameters() if "lora_" not in n]
    fork = _tensors(inputs.fork_adapter)
    assert len(policy) == len(ref) == len(fork)  # the policy and pi_K hold the fork's weights
    assert all(p.requires_grad for p in policy + critic) and not any(p.requires_grad for p in ref + base)
    prompts_, completions = [[5, 6, 7, 8], [9, 10, 11]], [[20, 21, 22], [23, 24, 25, 26]]
    items = [{"prompt_id": f"p{i}", "student_prompt_ids": p, "completion_token_ids": c, "reward": i}
             for i, (p, c) in enumerate(zip(prompts_, completions))]
    policy_opt = torch.optim.AdamW(policy, lr=1e-2)
    critic_opt, _ = train_critic.make_optimizer({"critic": world.cfg["phaseB"]["critic"]}, vm, 1e-2)

    def policy_update():
        student, mask = train_opsd.policy_logits(model, prompts_, completions, adapter=True, grad=True)
        targets = scoring.completion_targets(completions)
        logp = ppo.token_logprobs(student.detach(), targets)
        ppo.blended_backward(student, mask, targets, alpha=1.0, clip_eps=0.2, logp_old=logp,
                             advantages=torch.where(mask, torch.ones_like(logp), torch.zeros_like(logp)))
        assert all(p.grad is not None for p in policy) and all(p.grad is None for p in critic + ref + base)
        policy_opt.step()
        policy_opt.zero_grad(set_to_none=True)

    def critic_update():
        with vm.activated():
            train_critic.minibatch_backward(vm, critic_opt, items, train_critic.TokenBudget(10**6, 1))
        assert all(p.grad is not None for p in critic) and all(p.grad is None for p in policy + ref + base)
        critic_opt.step()
        critic_opt.zero_grad(set_to_none=True)

    for _ in range(2):  # each update after the other kind: still trainable, still gets gradients
        before_critic, before_ref = [p.detach().clone() for p in critic], [p.detach().clone() for p in ref]
        before_policy = [p.detach().clone() for p in policy]
        policy_update()
        assert all(torch.equal(a, p) for a, p in zip(before_critic, critic))  # "v" and the head unchanged
        assert any(not torch.equal(a, p) for a, p in zip(before_policy, policy))
        before_policy = [p.detach().clone() for p in policy]
        critic_update()
        assert all(torch.equal(a, p) for a, p in zip(before_policy, policy))  # the policy unchanged
        assert all(torch.equal(a, p) for a, p in zip(before_ref, ref))  # pi_K never moves
        assert all(p.requires_grad for p in policy + critic) and model.active_adapters == [train_ppo.POLICY]


def test_the_vllm_adapter_holds_exactly_the_policy_tensors(world):
    run, _ = train(world, "b2", steps=1)
    phase_a = _tensors(world.trunk / "adapters" / f"step_{K:04d}")  # a Phase A adapter
    for path in (run / "adapter_current", run / "adapters" / f"step_{K + 1:04d}", run / "resume" / "policy"):
        tensors = _tensors(path)
        assert sorted(tensors) == sorted(phase_a), path  # the same names and count: no "v", no "pi_K"
        assert not [p for p in path.iterdir() if p.is_dir()], path  # no adapter subdirectories
        config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
        assert config["r"] == 4


# --------------------------------------------------------------------------------------- the anchors


def test_anchor_1_refuses_a_policy_that_is_the_base_model_before_any_generation(world, monkeypatch):
    real = checkpoint.load_adapter_weights

    def load(model, adapter_dir, adapter_name="default"):
        if adapter_name != train_ppo.POLICY:  # the policy keeps its fresh adapter (B = 0): the base model
            real(model, adapter_dir, adapter_name)

    monkeypatch.setattr(checkpoint, "load_adapter_weights", load)
    with pytest.raises(train_ppo.TrunkError, match="anchor 1") as refused:
        train(world, "b4")
    assert "anchor 2" in str(refused.value)  # its tensors are not the fork's either
    assert no_generation(world)
    a1 = phase_b_meta(run_path(world, "b4"))["phaseB"]["anchors"]["probe_D"]
    assert not a1["ok"] and a1["rel_diff"] > world.cfg["phaseB"]["anchors"]["probe_rel_tol"]
    assert a1["measured"] == read_rows(world.trunk / "metrics.jsonl")[0]["probe_D"]  # the base's, as at step 0
    assert phase_b_meta(run_path(world, "b4"))["status"] == "failed"  # TrunkError: train_ppo.main exits with 2


def test_anchor_1_refuses_a_trunk_record_5_percent_off_and_a_refused_pilot_reports_it(world):
    path = world.trunk / "metrics.jsonl"
    rows = read_rows(path)
    for r in rows:
        if r["rollout_step"] == K:
            r["probe_D"] *= 1.05
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(train_ppo.TrunkError, match=r"anchor 1 .*failed") as refused:
        train(world, "b2")
    assert "anchor 2" not in str(refused.value) and "anchor 3" not in str(refused.value) and no_generation(world)
    meta = phase_b_meta(run_path(world, "b2"))
    assert meta["status"] == "failed" and not meta["phaseB"]["anchors"]["probe_D"]["ok"]
    assert meta["phaseB"]["anchors"]["sideways_critic"]["ok"]  # all three ran
    cfg = configure(world, "b2")
    with pytest.raises(train_ppo.TrunkError):
        train_ppo.train(cfg, pilot=True)
    report = json.loads((run_path(world, "b2", pilot=True) / "pilot_report.json").read_text(encoding="utf-8"))
    assert report["stopped"]["reason"] == "refused" and not report["anchors"]["probe_D"]["ok"]
    assert report["anchors"]["probe_D"]["rel_diff"] == pytest.approx(0.05 / 1.05)
    assert not report["projection"]["available"]


def test_anchor_2_refuses_a_vllm_adapter_with_a_tensor_that_differs(world, monkeypatch):
    real = checkpoint.save_adapter

    def perturb(tensors):
        key = sorted(tensors)[0]
        tensors[key] = tensors[key] + 1e-3

    def save(model, path, atomic=True, selected_adapters=None):
        out = real(model, path, atomic=atomic, selected_adapters=selected_adapters)
        if Path(path).name == train_opsd.ADAPTER_CURRENT:
            edit_safetensors(Path(path) / "adapter_model.safetensors", perturb)
        return out

    monkeypatch.setattr(checkpoint, "save_adapter", save)
    with pytest.raises(train_ppo.TrunkError, match="anchor 2") as refused:
        train(world, "b4")
    assert "anchor 1" not in str(refused.value) and no_generation(world)
    a2 = phase_b_meta(run_path(world, "b4"))["phaseB"]["anchors"]["vllm_adapter"]
    assert not a2["ok"] and a2["n_differences"] == 1


def test_anchor_3_refuses_a_perturbed_sideways_critic(world):
    edit_safetensors(world.ckpt / "value_head.safetensors", lambda t: t.update(bias=t["bias"] + 0.1))
    with pytest.raises(train_ppo.TrunkError, match="anchor 3") as refused:
        train(world, "b2")
    assert "anchor 1" not in str(refused.value) and no_generation(world)
    a3 = phase_b_meta(run_path(world, "b2"))["phaseB"]["anchors"]["sideways_critic"]
    assert not a3["ok"] and a3["max_abs_diff"] == pytest.approx(0.1, abs=1e-5) and a3["n_prompts"] == 6


@pytest.mark.parametrize("branch", ["b1", "b2"])
def test_anchor_4_refuses_a_stored_held_out_prompt_that_renders_otherwise(world, branch):
    path = heldout_path(world.runs / "critic")
    rows = pq.read_table(path).to_pylist()
    target = rows[0]["prompt_id"]
    for r in rows:
        if r["prompt_id"] == target:
            ids = r["student_prompt_ids"]
            r["student_prompt_ids"] = [*ids[:5], ord("X"), *ids[6:]]
    train_opsd._write_parquet(rows, train_critic.heldout_schema(), path)
    with pytest.raises(train_ppo.TrunkError, match="anchor 4") as refused:
        train(world, branch)
    assert f"the held-out student prompt of {target} differs at position 5" in str(refused.value)
    assert "anchor 5" not in str(refused.value) and no_generation(world)
    a4 = phase_b_meta(run_path(world, branch))["phaseB"]["anchors"]["prompt_rendering"]
    assert not a4["ok"] and a4["n_differences"] == 1
    diff = a4["differences"][0]
    assert (diff["where"], diff["prompt_id"], diff["position"]) == ("held-out student", target, 5)
    assert "X" in diff["stored"] and "X" not in diff["rendered"]  # the decoded window around it


@pytest.mark.parametrize("branch", ["b1", "b2"])
def test_anchor_4_refuses_a_probe_teacher_prompt_that_renders_otherwise(world, branch):
    def perturb(rows):
        rows[1]["teacher_prompt_ids"] = rows[1]["teacher_prompt_ids"][:-1]  # its last token lost

    write_probe_file(world, perturb)
    with pytest.raises(train_ppo.TrunkError, match="anchor 4") as refused:
        train(world, branch)
    assert f"the probe teacher prompt of {POOL[1]['id']} differs" in str(refused.value) and no_generation(world)
    a4 = phase_b_meta(run_path(world, branch))["phaseB"]["anchors"]["prompt_rendering"]
    diff = a4["differences"][0]
    assert a4["n_differences"] == 1 and diff["position"] == diff["stored_len"] == diff["rendered_len"] - 1


@pytest.mark.parametrize("branch", ["b1", "b2"])
def test_anchor_5_refuses_a_held_out_reward_the_grader_gives_otherwise(world, branch):
    path = heldout_path(world.runs / "critic")
    rows = pq.read_table(path).to_pylist()
    rows[3]["reward"] = 1 - rows[3]["reward"]  # flipped: the stored grade no longer matches
    rows[4]["reward"], rows[4]["grade_status"] = 1 - rows[4]["reward"], "timeout"  # not "ok": never compared
    train_opsd._write_parquet(rows, train_critic.heldout_schema(), path)
    with pytest.raises(train_ppo.TrunkError, match="anchor 5") as refused:
        train(world, branch)
    flipped = (rows[3]["prompt_id"], rows[3]["sample_idx"], rows[3]["reward"], 1 - rows[3]["reward"])
    assert str([flipped]) in str(refused.value) and "anchor 4" not in str(refused.value) and no_generation(world)
    a5 = phase_b_meta(run_path(world, branch))["phaseB"]["anchors"]["grader"]
    assert (a5["ok"], a5["compared"], a5["skipped"], a5["n_differences"]) == (False, 11, 1, 1)
    assert a5["differences"] == [dict(zip(("prompt_id", "sample_idx", "stored", "new"), flipped))]


# ------------------------------------------------------------------------------------------------- H2


def test_h2_is_measured_once_before_the_first_update_b3_after_its_warm_up(world, monkeypatch):
    events, seen = [], {}
    real_warmup, real_h2, real_backward = (train_ppo.PhaseB.warmup, train_ppo.PhaseB.measure_heldout_K,
                                           train_ppo.PhaseB.policy_backward)

    def warmup(self):
        events.append("warmup")
        return real_warmup(self)

    def measure(self):
        events.append("h2")
        out = real_h2(self)
        h = self.heldout()
        seen["v0"] = train_critic.predict_states(self.vm, h["prompt_ids"], train_critic.TokenBudget(10**6, 1))
        seen["ids"] = list(h["ids"])
        return out

    def policy_backward(self, mb, **kwargs):
        if "update" not in events:
            events.append("update")
        return real_backward(self, mb, **kwargs)

    monkeypatch.setattr(train_ppo.PhaseB, "warmup", warmup)
    monkeypatch.setattr(train_ppo.PhaseB, "measure_heldout_K", measure)
    monkeypatch.setattr(train_ppo.PhaseB, "policy_backward", policy_backward)
    run, _ = train(world, "b3")
    assert events == ["warmup", "h2", "update"]  # once, after the warm-up, before C_b and any update
    rows = pq.read_table(run / "critic_heldout_K.parquet").to_pylist()
    assert [r["prompt_id"] for r in rows] == [h["id"] for h in HELDOUT] == seen["ids"]
    assert [(r["source"], r["level"]) for r in rows] == [(h["source"], h["level"]) for h in HELDOUT]
    p = np.array([r["p_hat_k"] for r in rows])
    v0 = np.array([r["v0"] for r in rows])
    assert p.tolist() == [float(np.mean(rw)) for rw in HELDOUT_REWARDS]
    np.testing.assert_allclose(v0, seen["v0"], rtol=0, atol=1e-6)  # the warmed-up critic's V(s_0)
    h2 = json.loads((run / "critic_heldout_K.json").read_text(encoding="utf-8"))
    assert h2["ev"] == pytest.approx(stats.explained_variance(p, v0))
    assert h2["bias"] == pytest.approx(float(v0.mean() - p.mean()))
    assert h2["noise_ceiling"] == pytest.approx(stats.binomial_noise_ceiling(p, 2))
    ci = stats.bootstrap_ci(stats.explained_variance_rows, (p, v0), 10000, 0)  # critic.yaml's
    assert (h2["ev_ci"]["low"], h2["ev_ci"]["high"]) == pytest.approx((ci["low"], ci["high"]))
    assert (h2["n_prompts"], h2["n_samples"], h2["critic"], h2["after_warmup"]) == (6, 2, "fresh", True)
    assert h2["targets"]["adapter_id"] == rollout.adapter_sha256(world.trunk / "adapters" / f"step_{K:04d}")
    metrics = read_rows(run / "metrics.jsonl")
    assert metrics[0]["critic_heldout_K"] == h2 == phase_b_meta(run)["phaseB"]["critic_heldout_K"]
    assert "critic_heldout_K" not in metrics[1]
    assert h2["ev"] != 0.0  # the warm-up moved the critic off its constant start


def test_h2_refuses_held_out_targets_that_are_not_pi_K_s(world):
    path = heldout_path(world.runs / "critic")
    rows = pq.read_table(path).to_pylist()
    sha = rows[0]["adapter_id"]

    def write(adapter_ids):
        train_opsd._write_parquet([{**r, "adapter_id": a} for r, a in zip(rows, adapter_ids)],
                                  train_critic.heldout_schema(), path)

    write(["0" * 64] * len(rows))  # another adapter's samples: refused before b3's warm-up generates
    with pytest.raises(train_ppo.TrunkError, match="not pi_K's held-out targets"):
        train(world, "b3")
    assert no_generation(world)
    write([sha] + ["0" * 64] * (len(rows) - 1))  # two adapters
    with pytest.raises(train_ppo.TrunkError, match="2 adapter_id values"):
        train(world, "b4")
    adapter = world.trunk / "adapters" / f"step_{K:04d}"  # the trunk's adapter at K is not the fork's
    weights = adapter / "adapter_model.safetensors"
    original = weights.read_bytes()
    edit_safetensors(weights, lambda t: t.update({sorted(t)[0]: t[sorted(t)[0]] * 2.0}))
    write([rollout.adapter_sha256(adapter)] * len(rows))
    with pytest.raises(train_ppo.TrunkError, match="does not hold the fork adapter's tensors"):
        train(world, "b2")
    weights.write_bytes(original)
    write([sha] * len(rows))
    run, _ = train(world, "b4", steps=1)  # pi_K's targets again
    assert [r["step"] for r in read_rows(run / "metrics.jsonl")] == [K + 1]


# ------------------------------------------------------------------------------------------------- stops


def test_a_failed_rho_check_stops_before_any_update(world, monkeypatch):
    real = train_ppo.PhaseB.reference_pass

    def stale(self, items, groups, *, old_logprobs, kl):
        out = real(self, items, groups, old_logprobs=old_logprobs, kl=kl)
        for it in items:  # old log-probs that the policy does not reproduce
            it["old_logprob"] = it["old_logprob"] + 0.1
            it["logp_s"] = it["old_logprob"]
        return out

    monkeypatch.setattr(train_ppo.PhaseB, "reference_pass", stale)
    with pytest.raises(train_opsd.EarlyStopped, match="rho check failed") as stop:
        train(world, "b4")
    assert stop.value.info["reason"] == "rho_check" and stop.value.info["update_applied"] is False
    run = run_path(world, "b4")
    assert checkpoint.read_state_meta(run / "resume")["step"] == K  # the state of the fork
    saved, fork = _tensors(run / "resume" / "policy"), _tensors(world.trunk / "fork_step0002" / "adapter")
    assert saved.keys() == fork.keys() and all(torch.equal(saved[k], fork[k]) for k in fork)
    rows = read_rows(run / "metrics.jsonl")
    assert rows[-1]["early_stop"]["reason"] == "rho_check" and rows[-1]["branch"] == "b4"
    assert phase_b_meta(run)["status"] == "stopped"


def test_a_non_finite_loss_mid_step_saves_the_state_from_before_the_step(world, monkeypatch):
    real, calls = ppo.blended_backward, {"n": 0}

    def poisoned(*args, **kwargs):
        st = real(*args, **kwargs)
        calls["n"] += 1
        # calls 1-4: C_b's two terms on the two minibatches; 5-6: epoch 1's updates; 7: epoch 2's first minibatch
        if calls["n"] == 7:
            st = dataclasses.replace(st, ppo=dataclasses.replace(st.ppo, sum_loss=float("nan")))
        return st

    monkeypatch.setattr(ppo, "blended_backward", poisoned)
    with pytest.raises(train_opsd.EarlyStopped, match="the policy loss is nan") as stop:
        train(world, "b2")
    assert (stop.value.info["reason"], stop.value.info["epoch"]) == ("non_finite", 1)
    run = run_path(world, "b2")
    state = checkpoint.read_state_meta(run / "resume")
    assert state["step"] == K and state["C_b"] is not None  # before the step's first update; C_b kept
    saved, fork = _tensors(run / "resume" / "policy"), _tensors(world.trunk / "fork_step0002" / "adapter")
    assert all(torch.equal(saved[k], fork[k]) for k in fork)  # the two applied updates were put back
    critic = _tensors(run / "resume" / "critic")
    assert all(torch.equal(critic[k], v) for k, v in _tensors(world.ckpt).items())  # and the critic's
    policy = stop.value.info["policy"]  # terminal: the restored policy (the fork's) saved as adapters/step_000K
    assert policy["path"] == f"adapters/step_{K:04d}"
    assert policy["sha256"] == rollout.adapter_sha256(run / policy["path"])
    stopped = _tensors(run / policy["path"])
    assert all(torch.equal(stopped[k], fork[k]) for k in fork) and state["unstable"]["reason"] == "non_finite"


def poison_b1_update(monkeypatch, what: str, update: int = 2) -> None:
    """Make b1's ``update``-th opsd_update see a NaN ``what``: "loss" (losses.loss_value; the gradients stay finite)
    or "grad_norm" (the pre-clip norm clip_grad_norm_ returns, after it ran)."""
    seen = {"updates": 0, "updating": False}
    real_update, real_loss, real_clip = train_ppo.PhaseB.opsd_update, losses.loss_value, torch.nn.utils.clip_grad_norm_

    def opsd_update(self, *args, **kwargs):
        seen["updates"] += 1
        seen["updating"] = True
        try:
            return real_update(self, *args, **kwargs)
        finally:
            seen["updating"] = False

    def poisoned() -> bool:
        return seen["updating"] and seen["updates"] == update

    def loss_value(*args, **kwargs):
        value = real_loss(*args, **kwargs)
        return float("nan") if what == "loss" and poisoned() else value

    def clip_grad_norm_(*args, **kwargs):
        norm = real_clip(*args, **kwargs)
        return torch.tensor(float("nan")) if what == "grad_norm" and poisoned() else norm

    monkeypatch.setattr(train_ppo.PhaseB, "opsd_update", opsd_update)
    monkeypatch.setattr(losses, "loss_value", loss_value)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip_grad_norm_)


def guard_off(monkeypatch) -> None:
    """Phase A's default, train.stop_on_probe_rise null: opsd_update's non-finite guard off (Phase B turns it on)."""
    real_init = train_ppo.PhaseB.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self.stop_rise = None

    monkeypatch.setattr(train_ppo.PhaseB, "__init__", init)


@pytest.mark.parametrize("what", ["loss", "grad_norm"])
def test_a_non_finite_b1_stop_is_terminal_on_the_default_config(world, monkeypatch, what):
    """b1's second update sees a NaN loss (its gradients finite) or a NaN gradient norm. Phase A's guard, always on in
    Phase B, stops it through the stop path: the update is not applied, the state after K+1 updates is saved, the
    policy too, as adapters/step_<K+1> with its sha256, and a rerun is refused as unstable (exit 2)."""
    assert world.cfg["train"]["stop_on_probe_rise"] is None  # the default phaseB.yaml
    poison_b1_update(monkeypatch, what)
    match = "the loss is nan" if what == "loss" else "the pre-clip gradient norm nan"
    with pytest.raises(train_opsd.EarlyStopped, match=match) as stop:
        train(world, "b1")
    info, run = stop.value.info, run_path(world, "b1")
    assert (info["reason"], info["step"], info["state_step"], info["update_applied"]) == ("non_finite", K + 2, K + 1,
                                                                                         False)
    assert math.isnan(info["loss"]) if what == "loss" else math.isnan(info["grad_norm_preclip"])
    state = checkpoint.read_state_meta(run / "resume")
    assert state["step"] == K + 1  # the state after K+1 updates: nothing of the second applied
    saved, sampled = _tensors(run / "resume" / "policy"), _tensors(run / "adapter_current")
    assert all(torch.equal(saved[k], sampled[k]) for k in saved)  # what vLLM sampled the second batch with
    policy = {"path": f"adapters/step_{K + 1:04d}", "step": K + 1,
              "sha256": rollout.adapter_sha256(run / f"adapters/step_{K + 1:04d}")}
    assert info["policy"] == policy == phase_b_meta(run)["early_stop"]["policy"]
    stopped = _tensors(run / policy["path"])
    assert stopped.keys() == saved.keys() and all(torch.equal(stopped[k], saved[k]) for k in saved)
    rows = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in rows] == [K + 1, K + 2] and rows[-1]["early_stop"]["policy"] == policy
    assert state["unstable"] == {"reason": "non_finite", "step": K + 2, "state_step": K + 1, "policy": policy}
    assert phase_b_meta(run)["status"] == "stopped" and phase_b_meta(run)["phaseB"]["non_finite_guard"] is True
    with pytest.raises(train_opsd.ResumeError, match="stopped for non_finite at policy step 4.*never resumed"):
        train(world, "b1")
    assert len(read_rows(run / "metrics.jsonl")) == 2  # untouched


def test_without_the_guard_a_nan_loss_with_finite_gradients_was_applied_silently(world, monkeypatch):
    """Why b1 needs the guard on: with Phase A's default (guard off), the same NaN loss passes, since its gradient norm
    is finite, and the update is applied; the run ends "done" with no stop."""
    guard_off(monkeypatch)
    poison_b1_update(monkeypatch, "loss")
    poisoned, changed = train_ppo.PhaseB.opsd_update, []

    def opsd_update(self, *args, **kwargs):  # did the update move the policy?
        before = [p.detach().clone() for p in self.params]
        out = poisoned(self, *args, **kwargs)
        changed.append(any(not torch.equal(b, p) for b, p in zip(before, self.params)))
        return out

    monkeypatch.setattr(train_ppo.PhaseB, "opsd_update", opsd_update)
    run, _ = train(world, "b1")
    rows = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in rows] == [K + 1, K + 2] and not any("early_stop" in r for r in rows)
    assert math.isfinite(rows[-1]["grad_norm_preclip"]) and phase_b_meta(run)["status"] == "done"
    assert changed == [True, True]  # the NaN-loss update (the second) went through


def test_the_guard_changes_nothing_in_a_finite_b1_step(world, monkeypatch):
    """One finite b1 step leaves bitwise-identical adapter weights and optimizer state with the guard on (Phase B) and
    off (Phase A's default)."""
    on, _ = train(world, "b1", steps=1)
    guard_off(monkeypatch)
    off, _ = train(world, "b1", steps=1, out_root=str(world.runs / "guard_off"))
    assert on != off
    for part in ("resume/policy", f"adapters/step_{K + 1:04d}"):
        a, b = _tensors(on / part), _tensors(off / part)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), part
    opt_on, opt_off = (torch.load(d / "resume" / "policy_optimizer.pt", weights_only=False) for d in (on, off))
    assert opt_on["param_groups"] == opt_off["param_groups"] and opt_on["state"].keys() == opt_off["state"].keys()
    for i, st in opt_on["state"].items():
        assert st.keys() == opt_off["state"][i].keys()
        assert all(torch.equal(st[k], opt_off["state"][i][k]) for k in st)


def test_a_rising_probe_D_never_stops_b1(world, monkeypatch):
    """Phase B has no probe-rise rule: b1's probe_D rising 10x per probe step, from probe step 1 on (Phase A's rule
    would stop it at a 10% rise), runs to the end."""
    monkeypatch.setattr(train_opsd, "PROBE_RISE_MIN_STEP", 1)
    real = train_ppo.PhaseB.probes

    def probes(self, items, s):
        out = real(self, items, s)
        out["probe_D"] = 0.1 * 10.0 ** (s - K)
        self.probe_history[s] = out["probe_D"]
        return out

    monkeypatch.setattr(train_ppo.PhaseB, "probes", probes)
    run, _ = train(world, "b1", steps=3)
    rows = read_rows(run / "metrics.jsonl")
    history = {r["rollout_step"]: r["probe_D"] for r in rows if r["probe_D"] is not None}
    assert history == {K: pytest.approx(0.1), K + 2: pytest.approx(10.0)}
    assert train_opsd.probe_rise(history, K + 2, 0.10) is not None  # what Phase A's rule would have done
    assert not any("early_stop" in r for r in rows) and phase_b_meta(run)["status"] == "done"
    assert [r["step"] for r in rows] == [K + 1, K + 2, K + 3]


def test_a_non_finite_value_stops_through_the_stop_path_with_the_state_from_before_the_step(world, monkeypatch):
    real = train_ppo.PhaseB.value_pass
    seen = {"steps": 0}

    def value_pass(self, items):
        real(self, items)
        seen["steps"] += 1
        if seen["steps"] == 2:  # the second step's batch: after one update
            items[1]["value"][0] = np.nan

    monkeypatch.setattr(train_ppo.PhaseB, "value_pass", value_pass)
    with pytest.raises(train_opsd.EarlyStopped, match="not finite at 1") as stop:
        train(world, "b2")
    info = stop.value.info
    assert (info["reason"], info["n_nonfinite_values"], info["update_applied"], info["state_step"]) == (
        "non_finite_values", 1, False, K + 1)
    assert info["n_nonfinite_advantages"] >= 1  # the NaN spreads back through GAE
    run = run_path(world, "b2")
    state = checkpoint.read_state_meta(run / "resume")
    assert state["step"] == K + 1  # the state after the first step's updates: nothing of the second applied
    saved, after_first = _tensors(run / "resume" / "policy"), _tensors(run / "adapter_current")
    assert all(torch.equal(saved[k], after_first[k]) for k in saved)  # what vLLM sampled the second batch with
    rows = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in rows] == [K + 1, K + 2] and rows[-1]["early_stop"]["reason"] == "non_finite_values"
    assert rows[-1]["alpha"] == 1.0 and phase_b_meta(run)["status"] == "stopped"
    # terminal (v1.5): the stopped policy saved as adapters/step_<state_step>, its sha256 recorded with the stop
    policy = info["policy"]
    assert policy == {"path": f"adapters/step_{K + 1:04d}", "step": K + 1,
                      "sha256": rollout.adapter_sha256(run / f"adapters/step_{K + 1:04d}")}
    assert rows[-1]["early_stop"]["policy"] == policy == phase_b_meta(run)["early_stop"]["policy"]
    stopped = _tensors(run / policy["path"])
    assert stopped.keys() == saved.keys() and all(torch.equal(stopped[k], saved[k]) for k in saved)
    assert state["unstable"] == {"reason": "non_finite_values", "step": K + 2, "state_step": K + 1, "policy": policy}
    with pytest.raises(train_opsd.ResumeError, match="unstable and never resumed"):  # exit 2
        train(world, "b2")
    assert phase_b_meta(run)["status"] == "stopped" and len(read_rows(run / "metrics.jsonl")) == 2  # untouched


def test_a_sampler_gap_above_the_threshold_stops_a_ppo_branch_before_any_update(world):
    world.cfg["train"]["sampler_gap_stop"] = 0.05  # the fake engine's log-probs are ~5 nats from the tiny model's
    with pytest.raises(train_opsd.EarlyStopped, match="sampler gap") as stop:
        train(world, "b4")
    assert stop.value.info["reason"] == "sampler_gap" and stop.value.info["state_step"] == K
    row = read_rows(run_path(world, "b4") / "metrics.jsonl")[-1]
    assert (row["branch"], row["ramp"], row["alpha"], row["early_stop"]["reason"]) == ("b4", "ramp2", 0.5,
                                                                                       "sampler_gap")


def test_an_interrupted_checkpoint_write_leaves_the_previous_state_loadable(world, monkeypatch):
    """B3's state after step K+2 fails half-written: resume/ still holds the state after K+1, and a rerun resumes
    from it, redoes step K+2 exactly as an uninterrupted run does, and still counts the warm-up's rollouts."""
    real_save, saves = torch.save, {"n": 0}

    def save(obj, f, *args, **kwargs):
        if Path(f).name == "critic_optimizer.pt":
            saves["n"] += 1
            if saves["n"] == 3:  # the warm-up's state (at K), the state after K+1, then the one after K+2
                raise OSError("simulated: the disk filled up mid-write")
        return real_save(obj, f, *args, **kwargs)

    monkeypatch.setattr(torch, "save", save)
    with pytest.raises(OSError, match="simulated"):
        train(world, "b3")
    run = run_path(world, "b3")
    assert (run / "resume.tmp").is_dir()  # the half-written state
    assert checkpoint.read_state_meta(run / "resume")["step"] == K + 1  # the previous one, whole
    assert not (run / "resume.tmp").exists()  # cleared when the state was read
    monkeypatch.setattr(torch, "save", real_save)
    train(world, "b3")
    resumed = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in resumed] == [K + 1, K + 2] and [r["rollouts_total"] for r in resumed] == [12, 16]
    timing = runmeta.read_json(run / "timing.json")["phaseB"]
    assert (timing["start_step"], timing["rollouts"], timing["warmup_rollouts"], timing["total_rollouts"]) == (
        K + 1, 4, 8, 16)  # this session made one step; the run's counts include the first session's warm-up
    assert phase_b_meta(run)["phaseB"]["warmup"]["rollouts"] == 8  # kept from the first session
    world.cfg["run_dir"] = str(world.tmp_path / "straight")
    train(world, "b3")
    straight = read_rows(world.tmp_path / "straight" / "metrics.jsonl")
    for key in ("loss_ppo", "value_loss", "grad_norm_preclip", "final_kl_to_pi_K", "reward_mean", "clip_frac"):
        assert resumed[1][key] == pytest.approx(straight[1][key], rel=1e-6), key
    for sub in (f"adapters/step_{K + 2:04d}", f"critic/step_{K + 2:04d}"):
        a, b = _tensors(run / sub), _tensors(world.tmp_path / "straight" / sub)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), sub


# -------------------------------------------------------------------------------- identity and refusals


def test_a_run_dir_never_holds_another_branch_seed_or_trunk(world):
    run, _ = train(world, "b2", steps=1)
    for change in ({"phaseB": {"branch": "b4"}}, {"train": {"seed": 1}}, {"train": {"teacher_thinking": True}},
                   {"phaseB": {"ramp_steps": 3}}):
        cfg = copy.deepcopy(world.cfg)
        cfg["phaseB"]["branch"] = "b2"
        cfg["run_dir"] = str(run)
        for section, values in change.items():
            cfg[section].update(values)
        with pytest.raises(train_opsd.ResumeError, match=r"holds Phase B branch b2 \(ramp_steps 2\) of trunk van-s0"):
            train_ppo.train(cfg)


def test_a_resume_state_of_another_identity_or_an_incomplete_one_is_refused(world):
    run, cfg = train(world, "b2", steps=1)
    inputs = train_ppo.gather_inputs(cfg)
    _, pool_stats = train_opsd.load_pool(cfg)
    git = runmeta.git_info()

    def resume_point():
        return train_ppo.resume_point(run, cfg, chash=train_ppo.config_hash(cfg), inputs=inputs,
                                      pool_stats=pool_stats, git=git)

    assert resume_point()["step"] == K + 1
    state_file = run / "resume" / "state.json"
    meta = json.loads(state_file.read_text(encoding="utf-8"))
    for key, value in (("branch", "b4"), ("ramp_steps", 1), ("seed", 1), ("fork_step", 3), ("trunk", "van-s1"),
                       ("fork_adapter_sha256", "0" * 64), ("fork_state_sha256", "0" * 64), ("critic_source", "fresh"),
                       ("critic_lr", 0.03), ("critic_sha256", "0" * 64), ("pool_fingerprint", "other"),
                       ("config_hash", "0" * 16)):
        state_file.write_text(json.dumps({**meta, key: value}), encoding="utf-8")
        with pytest.raises(train_opsd.ResumeError, match=f"{key}: saved"):
            resume_point()
    state_file.write_text(json.dumps(meta), encoding="utf-8")
    (run / "resume" / "critic" / "value_head.safetensors").unlink()  # a part missing
    with pytest.raises(train_opsd.ResumeError, match="value_head.safetensors"):
        train(world, "b2", steps=2)
    state_file.unlink()  # files without the state.json written last
    with pytest.raises(train_opsd.ResumeError, match="no state.json"):
        resume_point()
    with pytest.raises(train_opsd.ResumeError, match="no state.json"):
        train(world, "b2", steps=2)


def test_a_resume_in_another_environment_is_refused_unless_allowed(world, monkeypatch):
    def session(torch_version):
        packages = {"torch": torch_version, "vllm": "0.9.2", "transformers": "4.57.1", "peft": "0.17.1",
                    "eval-anything_commit": "abc", "math-verify": "0.8.0"}
        return {"python": "3.12.4", "packages": packages,
                "platform": {"gpu_name": "AMD Instinct MI300X", "backend": "rocm"}}

    now = {"env": session("2.8.0+rocm6.4")}
    monkeypatch.setattr(runmeta, "session_env", lambda: copy.deepcopy(now["env"]))
    run, _ = train(world, "b2", steps=1)
    now["env"] = session("2.9.0+rocm6.4")
    with pytest.raises(runmeta.EnvChangeError, match=r"torch: 2.8.0\+rocm6.4 -> 2.9.0\+rocm6.4"):
        train(world, "b2", steps=2)
    assert [r["step"] for r in read_rows(run / "metrics.jsonl")] == [K + 1]  # refused before anything ran
    cfg = configure(world, "b2", steps=2)
    train_ppo.train(cfg, allow_env_change=True)
    history = phase_b_meta(run)["resume_history"]
    assert [h["start_step"] for h in history] == [K, K + 1] and history[0]["env"] == session("2.8.0+rocm6.4")
    assert history[1]["allow_env_change"] and history[1]["env_changes"] == ["torch: 2.8.0+rocm6.4 -> 2.9.0+rocm6.4"]
    assert train_ppo.build_parser().parse_args(["--branch", "b2", "--seed", "0", "--allow_env_change"]).allow_env_change


def write_probe_file(world, change=None) -> Path:
    """A shared probe file of three pool prompts, rendered as scripts/build_probe.py renders them (``change(rows)``
    edits the rows first), with its manifest; train.probe_file points to it (operational)."""
    tok, rows = StubChatTokenizer(), []
    for k, ex in enumerate(POOL[:3]):
        teacher = prompts.teacher_messages(ex["question"], ex["solution"])
        rows.append({"prompt_id": ex["id"], "sample_idx": 0,
                     "student_prompt_ids": prompts.encode(prompts.student_messages(ex["question"]), tok),
                     "teacher_prompt_ids": prompts.encode(teacher, tok), "completion_token_ids": [60 + k, 61, 62, EOS],
                     "source": ex["source"], "level": ex["level"],
                     "teacher_prompt_ids_thinking": prompts.encode(teacher, tok, thinking=True)})
    if change is not None:
        change(rows)
    manifest = {"prompt_ids": [r["prompt_id"] for r in rows], "seed": 0, "sample_idx": 0,
                "model_revision": world.cfg["model"]["revision"], "prompt_fingerprint": prompts.prompt_fingerprint()}
    path = world.tmp_path / "probe64.parquet"
    load_script("build_probe").write(rows, manifest, path)
    world.cfg["train"]["probe_file"] = str(path)  # operational: the trunk's settings still match
    return path


def test_probe64_D_is_measured_on_the_shared_probe_file(world):
    path = write_probe_file(world)
    run, _ = train(world, "b4")
    metrics = read_rows(run / "metrics.jsonl")
    assert [r["probe64_D"] is not None for r in metrics] == [True, False]  # with probe_D, at policy step K
    assert metrics[0]["probe64_D"] > 0 and metrics[0]["probe64_D"] != metrics[0]["probe_D"]
    info = phase_b_meta(run)["phaseB"]["probe_file"]
    assert info["sha256"] == runmeta.file_sha256(path) and info["n_prompts"] == 3
    rendering = phase_b_meta(run)["phaseB"]["anchors"]["prompt_rendering"]  # anchor 4 checks its prompts too
    assert rendering["ok"] and (rendering["n_checked"], rendering["n_probe_rows"]) == (6 + 2 * 3, 3)


def test_a_resume_needs_the_same_critic_and_settings(world):
    run, _ = train(world, "b2", steps=1)
    selection = Path(world.cfg["phaseB"]["critic"]["selection"])
    record = json.loads(selection.read_text(encoding="utf-8"))
    selection.write_text(json.dumps({**record, "selected_lr": 0.03}), encoding="utf-8")
    write_critic_at = selection.parent / train_critic.lr_name(0.03) / "checkpoints" / f"step_{K:04d}"
    shutil.copytree(world.ckpt, write_critic_at)
    with pytest.raises(train_opsd.ResumeError, match="critic_lr: saved 0.01, now 0.03"):
        train(world, "b2", steps=2)
    selection.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(train_opsd.ResumeError, match="config_hash"):
        train(world, "b2", steps=2, ppo={**world.cfg["phaseB"]["ppo"], "clip_eps": 0.1})
    train(world, "b2", steps=2)  # more steps: operational
    assert [r["step"] for r in read_rows(run / "metrics.jsonl")] == [K + 1, K + 2]


def test_missing_inputs_and_another_trunk_are_refused(world):
    selection = Path(world.cfg["phaseB"]["critic"]["selection"])
    selection.unlink()
    with pytest.raises(train_ppo.TrunkError, match="selection"):
        train(world, "b4")
    train(world, "b1", steps=1)  # b1 needs no critic
    cfg = configure(world, "b1")
    cfg["train"]["lr"] = 2.0e-3  # not the trunk's settings
    with pytest.raises(train_ppo.TrunkError, match="other Phase A settings"):
        train_ppo.train(cfg)
    assert train_ppo.main(["--branch", "b1", "--seed", "0", "--allow_dirty", "train.lr=2.0e-3",
                           f"phaseB.trunk_root={world.cfg['phaseB']['trunk_root']}"]) == 2


# ------------------------------------------------------------------------------------ the Hub's copy of a run


class FakeHubRepo:
    """An in-memory HF dataset repo behind scripts/hub_sync.py, whose real code runs in process (HfApi's
    create_repo, repo_info, whoami, file_exists and upload_folder; huggingface_hub.snapshot_download)."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.commits: list[dict] = []

    def whoami(self):
        return {"name": "tester"}

    def create_repo(self, repo_id, **kwargs):
        pass

    def repo_info(self, repo_id, **kwargs):
        return SimpleNamespace(private=True)

    def file_exists(self, repo_id, filename, repo_type=None):
        return filename in self.files

    def upload_folder(self, *, repo_id, repo_type, folder_path, path_in_repo, commit_message, ignore_patterns,
                      delete_patterns=None, allow_patterns=None):
        local = {p.relative_to(folder_path).as_posix(): p for p in Path(folder_path).rglob("*") if p.is_file()}
        added = {rel: p for rel, p in local.items() if not any(fnmatch.fnmatch(rel, pat) for pat in ignore_patterns)
                 and (allow_patterns is None or any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns))}
        base, deleted = path_in_repo.strip("/"), []
        for remote in list(self.files):
            rel = remote[len(base) + 1:] if remote.startswith(base + "/") else None
            if rel is not None and rel not in added and any(fnmatch.fnmatch(rel, p) for p in delete_patterns or ()):
                deleted.append(remote)
                del self.files[remote]
        for rel, p in added.items():
            self.files[f"{base}/{rel}"] = p.read_bytes()
        self.commits.append({"message": commit_message, "delete_patterns": delete_patterns, "deleted": deleted,
                             "added": sorted(added)})

    def snapshot_download(self, *, repo_id, repo_type, local_dir, allow_patterns=None):
        for path, content in self.files.items():
            if allow_patterns is None or any(fnmatch.fnmatch(path, p) for p in allow_patterns):
                target = Path(local_dir) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        return local_dir


def install_fake_hub(monkeypatch) -> tuple[FakeHubRepo, object]:
    """Every hub_sync.py call of the trainers (train_opsd.Hub and its subclasses) runs in process on a FakeHubRepo."""
    import huggingface_hub

    hub_sync, repo = load_script("hub_sync"), FakeHubRepo()
    monkeypatch.setattr(hub_sync, "_api", lambda api=None: repo)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", repo.snapshot_download)
    monkeypatch.setattr(train_opsd.Hub, "_call", lambda self, action, *extra: hub_sync.main(
        [action, "--repo", self.repo, *extra]))

    def output(self, action, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = hub_sync.main([action, "--repo", self.repo, *extra])
        return code, out.getvalue(), err.getvalue()

    monkeypatch.setattr(train_ppo.PhaseBHub, "_output", output)
    return repo, hub_sync


def test_a_fresh_start_over_a_run_the_hub_holds_is_refused_unless_restart_from_k(world, monkeypatch):
    repo, hub_sync = install_fake_hub(monkeypatch)
    cfg = configure(world, "b4", steps=1)
    train_ppo.train(cfg, hf_repo="me/runs")
    run, prefix = run_path(world, "b4"), "phaseB/b4-ramp2-van-s0"
    assert {f"{prefix}/resume/state.json", f"{prefix}/metrics.jsonl"} <= set(repo.files)
    assert phase_b_meta(run)["phaseB"]["hub_copy"] == {"remote_files": [], "restart_from_k": False}

    shutil.rmtree(run)  # another machine: the run dir is not here
    with pytest.raises(train_ppo.HubCopyError, match="already holds this run") as refused:
        train_ppo.train(cfg, hf_repo="me/runs")
    command = f"python scripts/hub_sync.py pull --repo me/runs --path {prefix} --dest {train_opsd._rel(world.runs)}"
    assert command in str(refused.value) and "--restart_from_k" in str(refused.value)
    assert not (run / runmeta.RUN_META).exists() and len(repo.commits) == 2  # nothing written, nothing pushed
    assert issubclass(train_ppo.HubCopyError, train_opsd.ResumeError)  # exit 2

    assert hub_sync.main(command.split()[2:]) == 0  # the command restores the run dir: a rerun resumes
    train_ppo.train(configure(world, "b4", steps=2), hf_repo="me/runs")
    assert [r["step"] for r in read_rows(run / "metrics.jsonl")] == [K + 1, K + 2]
    assert phase_b_meta(run)["phaseB"]["start_step"] == K + 1

    repo.files[f"{prefix}/rollouts/step_0099.parquet"] = b"a stale step"
    with pytest.raises(train_opsd.ResumeError, match="--restart_from_k starts b4-ramp2-van-s0 over"):
        train_ppo.train(cfg, hf_repo="me/runs", restart_from_k=True)  # a local resume state: refused
    shutil.rmtree(run)
    n = len(repo.commits)
    train_ppo.train(cfg, hf_repo="me/runs", restart_from_k=True)
    assert f"{prefix}/rollouts/step_0099.parquet" not in repo.files  # the first push deleted the old run's files
    assert repo.commits[n]["delete_patterns"] == ["**"] and f"{prefix}/rollouts/step_0099.parquet" in \
        repo.commits[n]["deleted"]
    assert all(c["delete_patterns"] is None for c in repo.commits[n + 1:])  # the first push only
    pbm = phase_b_meta(run)["phaseB"]
    assert pbm["hub_copy"]["restart_from_k"] and pbm["start_step"] == K
    assert sorted(pbm["hub_copy"]["remote_files"]) == ["metrics.jsonl", "resume/state.json"]
    assert phase_b_meta(run)["resume_history"][-1]["restart_from_k"] is True

    del repo.files[f"{prefix}/resume/state.json"]  # outputs, but nothing to resume from
    shutil.rmtree(run)
    with pytest.raises(train_ppo.HubCopyError, match="no resume state.*--restart_from_k"):
        train_ppo.train(cfg, hf_repo="me/runs")
    parser = train_ppo.build_parser()
    assert parser.parse_args(["--branch", "b2", "--seed", "0", "--restart_from_k"]).restart_from_k


# ----------------------------------------------------------------------------------------------- the pilot


def test_the_pilot_checks_the_start_evaluates_and_projects_decision_5(world, capsys, monkeypatch):
    pushes = []
    monkeypatch.setattr(train_opsd.Hub, "push", lambda self, *a, **k: pushes.append(self.repo) or 0.0)
    cfg = configure(world, "b2", steps=40, ramp_steps=10, warmup_rollout_steps=[60, 69])
    cfg["phaseB"]["pilot"]["steps"] = 2
    train_ppo.train(cfg, pilot=True, hours=10.0, hf_repo="me/runs")
    run = run_path(world, "b2", ramp=10, pilot=True)
    report = json.loads((run / "pilot_report.json").read_text(encoding="utf-8"))
    rows = read_rows(run / "metrics.jsonl")
    assert report["steps"] == [K + 1, K + 2] and len(rows) == 2 and report["alpha"] == [0.1, 0.2]
    assert "final_kl_to_pi_K" not in rows[-1] and "final_kl_to_base" not in rows[-1]  # a pilot's: none
    assert report["t_step_s"] == pytest.approx(sum(r["wall_seconds"] for r in rows) / 2)
    assert report["anchors"]["ok"] and report["anchors"]["sideways_critic"]["ok"]
    assert report["critic_heldout_K"] == rows[0]["critic_heldout_K"] and report["critic_heldout_K"]["critic"] == \
        "sideways"
    # the evals: the production one (both sets, mean@4, the last step's adapter), then MATH-500 alone
    production, math500 = world.fakes.evals
    assert production["sets"] == ["math500", "gsm8k"] and math500["sets"] == ["math500"]
    assert production["adapter_path"] == math500["adapter_path"] == run / "adapters" / f"step_{K + 2:04d}"
    assert production["limit"] is None and math500["limit"] is None and production["samples_per_prompt"] == 4
    evals = report["evals"]
    assert evals["limit"] is None and evals["t_eval_s"] >= 0 and evals["math500"]["t_s"] >= 0
    assert evals["math500"]["generation_s"] == 0.25 and evals["summary"]["gsm8k"]["metric"] == "mean@4"
    # the projection, from the measured per-phase means
    times = report["phase_times_s"]
    assert times == pytest.approx(train_ppo.phase_times(cfg, rows))
    assert times["t_cb"] == rows[0]["timings"]["ramp_constant"] and times["t_tn"] == rows[1]["timings"][
        "ramp_constant"]
    expected = train_ppo.projection(cfg, times, t_eval=evals["t_eval_s"], t_eval16=4 * evals["math500"]["t_s"],
                                    hours=10.0, pilot_hours=report["pilot_hours"])
    proj = report["projection"]
    assert proj["available"] and proj["evals_included"]
    assert [s["stage"] for s in proj["stages"]] == [s for s, _, _ in train_ppo.STAGE_PLAN]
    assert [s.get("hours") for s in proj["stages"]] == pytest.approx([s.get("hours") for s in expected["stages"]])
    assert report["largest_n_b"] == expected["largest_n_b"]
    assert report["C_b"] == rows[0]["C_b"] and report["rho_dev_mean"][0] == 0.0
    gap = (rows[0]["sampler_gap"] + rows[1]["sampler_gap"]) / 2
    assert report["sampler_gap_mean"] == pytest.approx(gap)
    assert report["sampler_gap_stop"] == pytest.approx(max(0.05, 4.0 * gap))  # for configs/phaseB.yaml
    policy, critic = report["adapters"]["policy"], report["adapters"]["critic"]
    assert policy["sha256"] == rollout.adapter_sha256(world.trunk / "fork_step0002" / "adapter")
    assert policy["kl_to_pi_K_at_fork"] == 0.0 and policy["vllm_first_adapter_is_the_fork_file"] is True
    assert (critic["source"], critic["adapter"], critic["lr"]) == ("sideways", "v", LR)
    trip = report["checkpoint_round_trip"]
    assert trip["ok"] and trip["step"] == K + 2 and trip["identity"] == "accepted" and trip["differences"] == []
    assert set(pushes) <= {None}  # no push from a pilot
    out = capsys.readouterr().out
    for text in ("Phase B pilot", "anchor 1, pi_K", "anchor 3, the sideways critic", "anchor 4, prompt rendering",
                 "anchor 5, the grader", "H2 at K", "evals at step",
                 "projection (decision 5", "1. the pilot: done", "6. seed 2", "the largest N_B", "C_b",
                 "alpha per step", "entropy per step", "policy adapter 'default'", "critic adapter 'v'",
                 "saved and loaded back through the resume path", ": identical", "train.sampler_gap_stop",
                 "constraints/rocm-phaseB.txt"):
        assert text in out, text


def test_a_pilot_stopped_early_still_reports_what_it_measured(world, capsys):
    world.cfg["train"]["sampler_gap_stop"] = 0.05  # the fake engine's gap is ~5 nats: the first step stops
    cfg = configure(world, "b2", steps=40, warmup_rollout_steps=[60, 69])
    with pytest.raises(train_opsd.EarlyStopped):
        train_ppo.train(cfg, pilot=True, pilot_eval="none")
    run = run_path(world, "b2", pilot=True)
    report = json.loads((run / "pilot_report.json").read_text(encoding="utf-8"))
    assert report["stopped"]["reason"] == "sampler_gap" and report["checkpoint_round_trip"] is None
    assert report["sampler_gap_mean"] == pytest.approx(report["stopped"]["value"])
    assert report["sampler_gap_stop"] == pytest.approx(4.0 * report["stopped"]["value"])
    assert report["alpha"] == [0.5] and report["adapters"]["policy"]["kl_to_pi_K_at_fork"] == 0.0
    assert report["adapters"]["policy"]["vllm_first_adapter_is_the_fork_file"] is True
    assert report["adapters"]["critic"]["source"] == "sideways" and report["C_b"] is None  # stopped before C_b
    assert report["anchors"]["ok"] and report["critic_heldout_K"]["n_prompts"] == 6  # the start's checks ran
    assert report["evals"] is None and not report["projection"]["available"]
    assert "did not measure" in report["projection"]["why"]
    assert phase_b_meta(run)["pilot_report"]["stopped"]["reason"] == "sampler_gap"
    assert "STOPPED: sampler_gap" in capsys.readouterr().out


def test_the_pilot_eval_argument():
    parse = train_ppo.build_parser().parse_args
    assert parse(["--branch", "b2", "--seed", "0"]).pilot_eval == "full"
    assert [parse(["--branch", "b2", "--seed", "0", "--pilot_eval", v]).pilot_eval for v in ("none", "full", "50")] == [
        "none", "full", 50]
    for bad in ("0", "some"):
        with pytest.raises(SystemExit):
            parse(["--branch", "b2", "--seed", "0", "--pilot_eval", bad])


# ------------------------------------------------------------------------------------------- the projection


def synthetic_rows():
    """Three pilot steps of the ramp (alpha 0.1, 0.2, 0.3): the first measures C_b and probes."""
    base = {"generate": 100.0, "grade": 10.0, "save": 4.0, "probe": 0.0, "old_logprobs": 20.0, "values": 8.0,
            "ramp_constant": 0.0, "teacher": 40.0, "policy_update": 80.0, "critic_update": 30.0}
    timings = [{**base, "probe": 30.0, "ramp_constant": 60.0}, {**base, "ramp_constant": 12.0, "teacher": 44.0},
               {**base, "ramp_constant": 14.0, "teacher": 42.0, "save": 7.0}]
    rows = [{"step": 51 + i, "rollout_step": 50 + i, "alpha": 0.1 * (i + 1), "timings": t, "wall_seconds": 400.0,
             "probe_D": 0.05 if i == 0 else None, **({"ramp_constant": {"C_b": 1.0}} if i == 0 else {})}
            for i, t in enumerate(timings)]
    return rows + [{"step": 54, "rollout_step": 53, "alpha": 0.4, "early_stop": {"reason": "sampler_gap"}}]


def test_the_projection_formulas_on_synthetic_timings():
    cfg = load_config("configs/phaseB.yaml")  # K 50, N_B 50, R 10, 2 epochs, the warm-up's 10 steps, margin 15%
    times = train_ppo.phase_times(cfg, synthetic_rows())
    t_gen = 100 + 10 + 5 + 30 / 10  # generate + grade + save (mean of 4, 4, 7) + the probe over probe_every
    assert times == pytest.approx({"t_gen": t_gen, "t_probe": 30.0, "t_ref": 20.0, "t_val": 8.0, "t_pol": 80.0,
                                   "t_crit": 30.0, "t_tea": 42.0, "t_cb": 60.0, "t_tn": 13.0, "n_steps": 3,
                                   "n_ramp_steps": 3})
    t_eval, t_eval16 = 600.0, 4 * 150.0
    t_sw = t_gen + 20 + 8 + 80 + 30
    ramp = 50 * t_sw + 9 * (42 + 13) + 60 + 5 * t_eval  # + its 5 evals (K+10 .. K+50)
    switch = 50 * t_sw + 5 * t_eval
    b1 = 50 * (t_gen + 20 / 10 + 42 / 2 + 80 / 2) + 6 * t_eval  # its reference pass every 10 steps; its fork eval
    b3 = ramp + 10 * (t_gen + 30 / 2)

    def h(seconds):
        return seconds * 1.15 / 3600

    primary, sw = h(2 * (b1 + 2 * ramp + b3)), h(4 * switch)
    finals = h((2 * 12 + 2 + 1) * t_eval16)  # seeds 0 and 1's runs, their pi_K and the base
    # seed 2 (v1.5.1): each run with its two mean@16 final evals, seed 2's pi_K eval with the first
    seed2_runs = [ramp + 3 * t_eval16, ramp + 2 * t_eval16, switch + 2 * t_eval16, switch + 2 * t_eval16,
                  b3 + 2 * t_eval16, b1 + 2 * t_eval16]
    seed2 = h(sum(seed2_runs))
    first = h(t_eval) + primary + sw + finals
    hours = first + h(seed2_runs[0] + seed2_runs[1]) + h(seed2_runs[2]) / 2  # two of seed 2's runs, with their evals
    proj = train_ppo.projection(cfg, times, t_eval=t_eval, t_eval16=t_eval16, hours=hours, pilot_hours=0.3)
    stages = {s["stage"]: s for s in proj["stages"]}
    assert [s["stage"] for s in proj["stages"]] == ["pilot", "base_eval", "primary", "switch", "final_evals", "seed2"]
    assert proj["available"] and proj["t_switch_step_s"] == pytest.approx(t_sw)
    assert [stages[k]["hours"] for k in ("pilot", "base_eval", "primary", "switch", "final_evals")] == pytest.approx(
        [0.3, h(t_eval), primary, sw, finals])
    assert stages["seed2"]["hours"] == pytest.approx(seed2) and stages["seed2"]["fits"] is False
    assert list(stages["seed2"]["runs"].values()) == pytest.approx([h(x) for x in seed2_runs])
    assert stages["final_evals"]["targets"] == {"runs": 12, "seeds": 2, "base": 1}
    assert stages["final_evals"]["running_total"] == pytest.approx(first)
    assert [stages[k]["fits"] for k in ("base_eval", "primary", "switch", "final_evals")] == [True] * 4
    assert stages["seed2"]["runs_that_fit"] == ["b2-ramp10-van-s2", "b4-ramp10-van-s2"]
    assert proj["total_hours"] == pytest.approx(first)
    # room for seed 2's first run but not its evals: no seed-2 run fits
    short = first + h(seed2_runs[0]) - 1.0e-6
    assert h(ramp) < short - first
    tight = train_ppo.projection(cfg, times, t_eval=t_eval, t_eval16=t_eval16, hours=short)
    assert [s for s in tight["stages"] if s["stage"] == "seed2"][0]["runs_that_fit"] == []
    exact = train_ppo.projection(cfg, times, t_eval=t_eval, t_eval16=t_eval16, hours=first + h(seed2_runs[0]) + 1e-9)
    assert [s for s in exact["stages"] if s["stage"] == "seed2"][0]["runs_that_fit"] == ["b2-ramp10-van-s2"]
    everything = train_ppo.projection(cfg, times, t_eval=t_eval, t_eval16=t_eval16, hours=None)
    assert {k: s["hours"] for k, s in ((s["stage"], s) for s in everything["stages"]) if k != "pilot"} == \
        pytest.approx({"base_eval": h(t_eval), "primary": primary, "switch": sw, "final_evals": finals,
                       "seed2": seed2})

    def primary_hours(n):
        evals = len(train_ppo.eval_steps(cfg, n)) * t_eval
        r = n * t_sw + 9 * (42 + 13) + 60 + evals
        return h(2 * (n * (t_gen + 20 / 10 + 42 / 2 + 80 / 2) + evals + t_eval + 3 * r + 10 * (t_gen + 30 / 2)))

    assert proj["hours_for_min_steps"] == pytest.approx(primary_hours(30))
    assert proj["largest_n_b"] == max(n for n in range(30, 51) if primary_hours(n) <= hours)
    tight = train_ppo.projection(cfg, times, t_eval=t_eval, t_eval16=t_eval16, hours=primary_hours(30) * 0.99)
    assert tight["largest_n_b"] is None
    without = train_ppo.projection(cfg, times, t_eval=None, t_eval16=None, hours=hours)
    assert not without["evals_included"] and {s["stage"]: s for s in without["stages"]}["base_eval"]["hours"] == 0.0
    switch_cfg = load_config("configs/phaseB_switch.yaml")
    assert "switch pilot cannot estimate b1 or the ramp" in train_ppo.projection(
        switch_cfg, times, t_eval=t_eval, t_eval16=t_eval16, hours=hours)["why"]
    b1_cfg = load_config("configs/phaseB.yaml", ["phaseB.branch=b1"])
    assert "b1 pilot" in train_ppo.projection(b1_cfg, times, t_eval=t_eval, t_eval16=t_eval16, hours=hours)["why"]
    one_step = train_ppo.phase_times(cfg, synthetic_rows()[:1])
    assert one_step["t_tn"] is None and "t_tn" in train_ppo.projection(cfg, one_step, t_eval=1.0, t_eval16=1.0,
                                                                       hours=1.0)["why"]


# ---------------------------------------------------------------------------------------- config and pins


# (branch, seed) -> train_ppo.config_hash of configs/phaseB.yaml: a resume state must match it
PHASE_B = {("b1", 0): "bfbd79762031976a", ("b2", 0): "0556d6183a15eea6", ("b3", 0): "d38d14e6eb129044",
           ("b4", 0): "0d28a18958f1f87c", ("b1", 1): "50a3d5d6005a860a", ("b2", 1): "57346a9edb287446",
           ("b3", 1): "2bae7bcd3db98f9a", ("b4", 1): "7553d0d2d767e62a"}
# v1.4: seed 2 (its trunk van-s2 runs with Phase B's Phase A settings), and the switch variant
PHASE_B_SEED2 = {("b1", 2): "481919e6bf1a8d1c", ("b2", 2): "0b13e5f3d5146301", ("b3", 2): "5433f587763c0059",
                 ("b4", 2): "1e806bede7877b05"}
PHASE_B_SWITCH = {("b2", 0): "84c54c089ac377a2", ("b4", 0): "ec7f0282e7ccf9cb", ("b2", 1): "8b9977bbcc9c131b",
                  ("b4", 1): "e2fb63e6f19dba53", ("b2", 2): "759e31e73dfeb908", ("b4", 2): "9cdc55e3f8e0e5c1"}
VAN_S2 = "1013129f5a6bb655"  # train_opsd.config_hash of van-s2's Phase A settings (its trunk recorded it)


def test_phase_b_continues_the_vanilla_trunks_settings_and_keeps_every_existing_pin():
    from test_config_pins import CRITIC, PHASE_A

    trunks = {"van-s0": PHASE_A["van-s0"][1], "van-s1": PHASE_A["van-s1"][1], "van-s2": VAN_S2}
    for seed in (0, 1, 2):
        cfg = load_config("configs/phaseB.yaml", [f"train.seed={seed}"])
        train_ppo.validate_config(cfg)
        part = train_ppo.phase_a_part(cfg)
        assert train_opsd.config_hash(part) == trunks[f"van-s{seed}"]
        if seed < 2:
            assert train_opsd.config_hash_v1(part) == PHASE_A[f"van-s{seed}"][2]
        assert train_ppo.trunk_name(cfg) == f"van-s{seed}"
    assert train_critic.config_hash(load_config("configs/critic.yaml")) == CRITIC
    for config, pins in (("configs/phaseB.yaml", {**PHASE_B, **PHASE_B_SEED2}),
                         ("configs/phaseB_switch.yaml", PHASE_B_SWITCH)):
        hashes = {(b, seed): train_ppo.config_hash(load_config(config, [f"phaseB.branch={b}", f"train.seed={seed}"]))
                  for b, seed in pins}
        assert hashes == pins  # the branch, the seed and the variant are part of it
    base = load_config("configs/phaseB.yaml")
    same = load_config("configs/phaseB.yaml", [
        "phaseB.steps=30", "phaseB.eval_every=5", "phaseB.pilot.margin=0.3", "engine.gpu_memory_utilization=0.5",
        "train.micro_batch_tokens=4096", "phaseB.anchors.probe_rel_tol=5.0e-2", "phaseB.anchors.v0_abs_tol=0.1",
        "phaseB.critic_heldout.bootstrap_replicates=100", "phaseB.final_eval.samples_per_prompt=8",
        "phaseB.analysis.ev_margin=0.1", "phaseB.analysis.require_sign_agreement=false"])
    assert train_ppo.config_hash(same) == train_ppo.config_hash(base)  # operational
    for override in ("phaseB.ppo.clip_eps=0.1", "phaseB.ramp_steps=1"):
        assert train_ppo.config_hash(load_config("configs/phaseB.yaml", [override])) != train_ppo.config_hash(base)


def test_phase_b_config_matches_the_brief_and_refuses_bad_values():
    cfg = load_config("configs/phaseB.yaml")
    pb = cfg["phaseB"]
    assert (pb["fork_step"], pb["steps"], pb["ramp_steps"], pb["eval_every"], pb["warmup_rollout_steps"]) == (
        50, 50, 10, 10, [100, 109])
    assert pb["ppo"] == {"clip_eps": 0.2, "epochs": 2, "minibatches": 4, "lambda_actor": 0.95, "lambda_critic": 1.0,
                         "gamma": 1.0, "rho_tol": 1.0e-3, "whiten_eps": 1.0e-8}
    assert (pb["critic"]["head_lr_mult"], pb["critic"]["warmup_steps"], pb["critic"]["grad_clip"]) == (10, 10, 1.0)
    assert pb["critic"]["selection"] == "runs/critic/van-s0/w0-49/selection.json"
    critic = load_config("configs/critic.yaml")["critic"]  # the sideways critic's init and optimizer settings
    for key in ("head_lr_mult", "betas", "eps", "weight_decay", "warmup_steps", "grad_clip", "head_init_bias",
                "micro_batch_tokens", "min_micro_batch_tokens", "window"):
        assert pb["critic"][key] == critic[key], key
    assert pb["fork_step"] == critic["fork_step"]
    assert pb["anchors"] == {"probe_rel_tol": 2.0e-2, "v0_abs_tol": 2.0e-2}
    assert pb["critic_heldout"] == {key: critic[key] for key in ("bootstrap_replicates", "bootstrap_seed")}
    assert pb["final_eval"] == {"samples_per_prompt": 16, "sets": ["math500"], "out_root": "runs/phaseB_final"}
    assert pb["analysis"] == {"ev_margin": 5.0e-2, "accuracy_margin": 1.0e-2, "require_sign_agreement": True}
    assert load_config("configs/phaseB_switch.yaml")["phaseB"] == {**pb, "ramp_steps": 1}  # only the ramp differs
    # one engine setting for the pilots, the runs and the evals (v1.5.1), operational: no hash moves
    assert cfg["engine"]["gpu_memory_utilization"] == 0.25 == load_config("configs/phaseB_switch.yaml")["engine"][
        "gpu_memory_utilization"] and "engine.gpu_memory_utilization" in train_ppo.OPERATIONAL_KEYS
    tc = cfg["train"]
    assert (tc["lr"], tc["warmup_steps"], tc["grad_clip"], tc["prompts_per_step"], tc["rollouts_per_prompt"]) == (
        5.0e-6, 10, 1.0, 32, 4)
    lo, hi = pb["warmup_rollout_steps"]
    assert (hi - lo + 1) * tc["prompts_per_step"] * tc["rollouts_per_prompt"] == 1280  # B3's warm-up rollouts
    assert tc["sampler_gap_stop"] == 0.05 and (pb["pilot"]["gap_stop_floor"], pb["pilot"]["gap_stop_factor"]) == (
        0.05, 4.0)  # until the pilot's value is committed
    assert train_ppo.eval_steps(cfg, 50) == [60, 70, 80, 90, 100]
    assert train_ppo.eval_steps(cfg, 25) == [60, 70, 75] and train_ppo.eval_steps(cfg, 15) == [60, 65]
    assert [s for s in range(51, 101) if train_ppo.push_plan(s, 100, cfg)[1]] == [60, 80, 100]
    for override, match in [("phaseB.steps=51", "must be <= 100"), ("phaseB.branch=b5", "branch"),
                            ("phaseB.ppo.lambda_critic=0.9", "lambda_critic"), ("train.arm=sq", "vanilla"),
                            ("phaseB.critic.window=[0, 50]", "end before"), ("phaseB.ppo.rho_tol=0", "rho_tol"),
                            ("phaseB.ppo.gamma=0.99", "gamma"), ("phaseB.pilot.gap_stop_factor=0", "gap_stop"),
                            ("phaseB.anchors.probe_rel_tol=0", "probe_rel_tol"),
                            ("phaseB.anchors.v0_abs_tol=-1.0", "v0_abs_tol"),
                            ("phaseB.critic_heldout.bootstrap_replicates=0", "bootstrap_replicates"),
                            ("phaseB.final_eval.sets=[]", "final_eval.sets"),
                            ("phaseB.final_eval.samples_per_prompt=0", "samples_per_prompt"),
                            ("phaseB.analysis.ev_margin=-1.0", "ev_margin"),
                            ("phaseB.analysis.require_sign_agreement=1", "require_sign_agreement")]:
        with pytest.raises(ConfigError, match=match):
            train_ppo.validate_config(load_config("configs/phaseB.yaml", [override]))
    for path in ("configs/phaseB.yaml", "configs/phaseB_switch.yaml"):  # no probe-rise threshold in any Phase B run
        assert load_config(path)["train"]["stop_on_probe_rise"] is None
        with pytest.raises(ConfigError, match="stop_on_probe_rise must be null in Phase B"):
            train_ppo.validate_config(load_config(path, ["train.stop_on_probe_rise=0.1"]))
    for ramp in (1, 3):
        with pytest.raises(ConfigError, match="b1 has no ramp"):
            train_ppo.validate_config(load_config("configs/phaseB.yaml", ["phaseB.branch=b1",
                                                                          f"phaseB.ramp_steps={ramp}"]))


def test_a_trunk_recorded_with_the_old_hash_formula_is_checked_with_it(tmp_path):
    """van-s0's run_meta predates hash_version 2: its config_hash is config_hash_v1, plus the two settings that formula
    left out, which must equal the trunk's recorded config."""
    cfg = load_config("configs/phaseB.yaml")
    part = train_ppo.phase_a_part(cfg)
    trunk = tmp_path / "van-s0"
    runmeta.write_stage_meta(trunk, {"stage": "phaseA", "config": part,
                                     "phaseA": {"config_hash": train_opsd.config_hash_v1(part)}})
    meta = runmeta.read_run_meta(trunk)["stages"]["phaseA"]
    train_ppo.check_trunk_config(cfg, trunk, meta)  # passes
    changed = copy.deepcopy(cfg)
    changed["grading"]["timeout_s"] = 30  # outside the old formula, but other rewards
    with pytest.raises(train_ppo.TrunkError, match="grading.timeout_s: 10 in run_meta.json, now 30"):
        train_ppo.check_trunk_config(changed, trunk, meta)
    changed = copy.deepcopy(cfg)
    changed["train"]["seed"] = 1  # another trunk's settings
    with pytest.raises(train_ppo.TrunkError, match="a5c1e99 formula"):
        train_ppo.check_trunk_config(changed, trunk, meta)
