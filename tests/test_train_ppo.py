"""Phase B end to end on CPU: a real tiny Phase A trunk (train_opsd on conftest's fake vLLM engine and grader with a
tiny Qwen3) forked at K = 2, a sideways critic checkpoint, then the four branches. No GPU, no network."""

from __future__ import annotations

import copy
import dataclasses
import json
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
    train_critic,
    train_opsd,
    train_ppo,
)
from critic_handoff.config import ConfigError, derive_seed, load_config, revisions  # noqa: E402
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


def patch_world(mp) -> SimpleNamespace:
    """In-process stand-ins for vLLM, the grader, the train pool, the model and the evals."""
    install_fake_vllm(mp)
    mp.setattr(grading, "GradingPool", FakeGradingPool)
    mp.setattr(FakeGradingPool, "instances", [])
    mp.setattr(data, "load_train_pool", lambda cfg: (copy.deepcopy(POOL), {"n_prompts": len(POOL),
                                                                           "fingerprint": "tp"}))
    mp.setattr(scoring, "load_model", lambda cfg, device: make_tiny_qwen3(vocab_size=256, max_position_embeddings=1024))
    engines, evals = [], []

    def make_llm(cfg, enable_lora=False):
        assert enable_lora
        engines.append(FakeEngine())
        return engines[-1]

    def eval_checkpoint(cfg, adapter_path=None, **kwargs):
        assert (Path(adapter_path) / "adapter_model.safetensors").is_file()
        evals.append({"adapter_path": Path(adapter_path), **kwargs})
        return {"results_path": None, "wall_seconds": 1.0, "dataset_revisions": {}, "grading": {"scorer_calls": 1},
                "summary": {"math500": {"metric": "mean@4", "score": 0.5, "n": 2}}}

    mp.setattr(rollout, "make_llm", make_llm)
    mp.setattr(evaluation, "eval_checkpoint", eval_checkpoint)
    return SimpleNamespace(engines=engines, evals=evals)


def write_inputs(files: Path, cfg) -> None:
    files.mkdir(parents=True, exist_ok=True)
    (files / "pool.jsonl").write_text("".join(json.dumps({"id": ex["id"], "source": ex["source"], "level": ex["level"],
                                                          "p_hat": 0.5}) + "\n" for ex in POOL), encoding="utf-8")
    (files / "heldout.json").write_text(json.dumps({"math500": [], "gsm8k_test": [], "critic_heldout": [],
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


@pytest.fixture(scope="module")
def trunk_template(tmp_path_factory):
    """runs/phaseA/van-s0: a real tiny Phase A run of K steps (fork state at K), built once for the module."""
    root = tmp_path_factory.mktemp("template")
    with pytest.MonkeyPatch.context() as mp:
        checkout = GitCheckout(root / "git")
        mp.setattr(runmeta, "repo_root", lambda: checkout.root)
        patch_world(mp)
        cfg = load_config("configs/phaseA.yaml")
        write_inputs(root / "files", cfg)
        phase_a_settings(cfg, root / "files")
        cfg["run_dir"] = str(root / "runs" / "phaseA" / "van-s0")
        train_opsd.train(cfg)
        # the trunk continued, for comparing Phase B's batches with Phase A's
        cfg["train"].update(steps=K + 2, eval_steps=[])
        cfg["run_dir"] = str(root / "continued")
        world = patch_world(mp)
        train_opsd.train(cfg)
        continued_calls = list(world.engines[-1].calls)
    return SimpleNamespace(root=root, continued_calls=continued_calls)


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


@pytest.fixture
def world(trunk_template, tmp_path, monkeypatch, git_checkout):
    """A Phase B config on the copied trunk, a sideways critic, the stand-ins, and a clean git checkout under test."""
    runs = tmp_path / "runs"
    shutil.copytree(trunk_template.root / "runs" / "phaseA", runs / "phaseA")
    files = tmp_path / "files"
    shutil.copytree(trunk_template.root / "files", files)
    fakes = patch_world(monkeypatch)
    cfg = load_config("configs/phaseB.yaml")
    phase_a_settings(cfg, files)
    # the trunk ran from these paths: the pool file's location is not hashed (only its content, via the pool)
    cfg["train"].update(pool_file=str(trunk_template.root / "files" / "pool.jsonl"),
                        heldout_file=str(trunk_template.root / "files" / "heldout.json"))
    ckpt = write_critic(runs / "critic", cfg)
    pb = cfg["phaseB"]
    pb.update(trunk_root=str(runs / "phaseA"), critic_root=str(runs / "critic"), out_root=str(runs / "phaseB"),
              pilot_root=str(runs / "phaseB_pilot"), fork_step=K, steps=2, ramp_steps=2, eval_every=2,
              eval_always=[], warmup_rollout_steps=[6, 7])
    pb["critic"].update(selection=str(runs / "critic" / "van-s0" / "w0-1" / "selection.json"), window=[0, 1],
                        micro_batch_tokens=700, min_micro_batch_tokens=8)
    return SimpleNamespace(cfg=cfg, runs=runs, ckpt=ckpt, fakes=fakes, tmp_path=tmp_path, monkeypatch=monkeypatch,
                           trunk=runs / "phaseA" / "van-s0", template=trunk_template, git=git_checkout)


def train(world, branch, **pb):
    cfg = copy.deepcopy(world.cfg)
    cfg["phaseB"].update(branch=branch, **pb)
    train_ppo.train(cfg)
    return train_ppo.run_dir_for(cfg), cfg


def _tensors(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(path / "adapter_model.safetensors"))


def policy_params(model) -> dict:
    names = set(checkpoint.adapter_parameter_names(model, train_ppo.POLICY))
    return {n: p.detach().clone() for n, p in model.named_parameters() if n in names}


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
    rows = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in rows] == [K + 1, K + 2] and [r["rollout_step"] for r in rows] == [K, K + 1]
    assert {r["branch"] for r in rows} == {branch}
    assert rows[0]["kl_to_pi_K"] == 0.0 and rows[1]["kl_to_pi_K"] > 0  # the fork's policy, then an updated one
    for row in rows:
        for key in ("reward_mean", "truncation_rate", "finished_accuracy", "mean_completion_len", "n_tokens",
                    "sampler_gap", "probe_D", "kl_to_base", "kl_to_pi_K", "grad_norm_preclip", "lr", "timings",
                    "peak_gpu_mem_gb", "rollout_sha", "prompt_ids_sha", "by_group", "n_truncated_output",
                    "n_truncated_context", "n_empty", "adapter_id", "micro_batch_tokens", "rollouts_total"):
            assert key in row, key
    assert rows[0]["probe_D"] is not None and rows[1]["probe_D"] is None  # probe_every = 2: policy step K
    warmup = 8 if branch == "b3" else 0
    assert [r["rollouts_total"] for r in rows] == [warmup + 4, warmup + 8]  # B3 is charged for its warm-up
    table = pq.read_table(run / "rollouts" / f"step_{K:04d}.parquet")
    assert table.schema.names == train_ppo.rollout_schema().names
    first = table.to_pylist()
    assert len(first) == 4 and {r["branch"] for r in first} == {branch} and {r["step"] for r in first} == {K}
    for r in first:
        n = r["completion_len"]
        assert len(r["old_logprob"]) == len(r["D"]) == len(r["sampler_logprobs"]) == n
    meta = runmeta.read_run_meta(run)["stages"]["phaseB"]
    pbm = meta["phaseB"]
    assert meta["status"] == "done" and (pbm["branch"], pbm["seed"], pbm["trunk"]) == (branch, 0, "van-s0")
    assert pbm["fork_adapter_sha256"] == rollout.adapter_sha256(world.trunk / "fork_step0002" / "adapter")
    assert meta["resume_history"][0]["env"]["python"] and pbm["config_hash"] == train_ppo.config_hash(cfg)
    state = checkpoint.read_state_meta(run / "resume")
    assert state["step"] == K + 2 and state["branch"] == branch and state["fork_step"] == K and state["seed"] == 0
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
    if branch == "b2":
        assert pbm["critic"]["sha256"] is not None
    if branch == "b3":
        assert sorted(p.name for p in (run / "warmup").glob("*.parquet")) == ["step_0006.parquet", "step_0007.parquet"]
        assert [r["rollout_step"] for r in read_rows(run / "warmup" / "metrics.jsonl")] == [6, 7]
        assert (timing["warmup_rollouts"], timing["total_rollouts"]) == (8, 16)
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
    run = world.runs / "phaseB" / "b2-s0"
    assert checkpoint.read_state_meta(run / "resume")["step"] == K + 1  # saved after the first update (C_b)
    measured = {"n": 0}
    real_measure = train_ppo.PhaseB.measure_ramp_constant

    def counting(self, items, groups):
        measured["n"] += 1
        return real_measure(self, items, groups)

    monkeypatch.setattr(train_ppo.PhaseB, "ppo_step", real_step)
    monkeypatch.setattr(train_ppo.PhaseB, "measure_ramp_constant", counting)
    train(world, "b2", ramp_steps=3)
    assert measured["n"] == 0  # the resume reuses C_b
    resumed = read_rows(run / "metrics.jsonl")
    assert [r["step"] for r in resumed] == [K + 1, K + 2]
    assert runmeta.read_run_meta(run)["stages"]["phaseB"]["phaseB"]["start_step"] == K + 1

    world.cfg["run_dir"] = str(world.tmp_path / "straight")  # the same run without the crash
    train(world, "b2", ramp_steps=3)
    straight = read_rows(world.tmp_path / "straight" / "metrics.jsonl")
    assert resumed[1]["alpha"] == straight[1]["alpha"] == pytest.approx(2 / 3)  # still in the ramp
    assert resumed[1]["C_b"] == straight[1]["C_b"] == straight[0]["ramp_constant"]["C_b"]
    for key in ("loss_ppo", "loss_opsd", "value_loss", "grad_norm_preclip", "kl_to_pi_K", "reward_mean", "clip_frac"):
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

    def reference_pass(self, items, groups, *, old_logprobs):
        out = real_ref(self, items, groups, old_logprobs=old_logprobs)
        for it in items:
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
    logits and values at every padded position leave the run bit-identical."""
    world.cfg["train"]["micro_batch_tokens"] = 2000  # operational
    ppo_cfg = {**world.cfg["phaseB"]["ppo"], "minibatches": 1}
    alone, shapes = [], []
    real_ref = train_ppo.PhaseB.reference_pass

    def reference_pass(self, items, groups, *, old_logprobs):
        out = real_ref(self, items, groups, old_logprobs=old_logprobs)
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
                "probe_D", "kl_to_base", "clip_frac", "approx_kl", "rho_dev_mean", "C_b", "adv_mean_raw",
                "online_pre_update_token_mse"):
        assert [r[key] for r in a] == [r[key] for r in b], key
    for sub in (f"adapters/step_{K + 2:04d}", f"critic/step_{K + 2:04d}"):
        x, y = _tensors(clean / sub), _tensors(poisoned / sub)
        assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x), sub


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


# ------------------------------------------------------------------------------------------------- stops


def test_a_failed_rho_check_stops_before_any_update(world, monkeypatch):
    real = train_ppo.PhaseB.reference_pass

    def stale(self, items, groups, *, old_logprobs):
        out = real(self, items, groups, old_logprobs=old_logprobs)
        for it in items:  # old log-probs that the policy does not reproduce
            it["old_logprob"] = it["old_logprob"] + 0.1
            it["logp_s"] = it["old_logprob"]
        return out

    monkeypatch.setattr(train_ppo.PhaseB, "reference_pass", stale)
    with pytest.raises(train_opsd.EarlyStopped, match="rho check failed") as stop:
        train(world, "b4")
    assert stop.value.info["reason"] == "rho_check" and stop.value.info["update_applied"] is False
    run = world.runs / "phaseB" / "b4-s0"
    assert checkpoint.read_state_meta(run / "resume")["step"] == K  # the state of the fork
    saved, fork = _tensors(run / "resume" / "policy"), _tensors(world.trunk / "fork_step0002" / "adapter")
    assert saved.keys() == fork.keys() and all(torch.equal(saved[k], fork[k]) for k in fork)
    rows = read_rows(run / "metrics.jsonl")
    assert rows[-1]["early_stop"]["reason"] == "rho_check" and rows[-1]["branch"] == "b4"
    assert runmeta.read_run_meta(run)["stages"]["phaseB"]["status"] == "stopped"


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
    run = world.runs / "phaseB" / "b2-s0"
    state = checkpoint.read_state_meta(run / "resume")
    assert state["step"] == K and state["C_b"] is not None  # before the step's first update; C_b kept
    saved, fork = _tensors(run / "resume" / "policy"), _tensors(world.trunk / "fork_step0002" / "adapter")
    assert all(torch.equal(saved[k], fork[k]) for k in fork)  # the two applied updates were put back
    critic = _tensors(run / "resume" / "critic")
    assert all(torch.equal(critic[k], v) for k, v in _tensors(world.ckpt).items())  # and the critic's


def test_a_sampler_gap_above_the_threshold_stops_a_ppo_branch_before_any_update(world):
    world.cfg["train"]["sampler_gap_stop"] = 0.05  # the fake engine's log-probs are ~5 nats from the tiny model's
    with pytest.raises(train_opsd.EarlyStopped, match="sampler gap") as stop:
        train(world, "b4")
    assert stop.value.info["reason"] == "sampler_gap" and stop.value.info["state_step"] == K
    row = read_rows(world.runs / "phaseB" / "b4-s0" / "metrics.jsonl")[-1]
    assert (row["branch"], row["alpha"], row["early_stop"]["reason"]) == ("b4", 0.5, "sampler_gap")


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
    run = world.runs / "phaseB" / "b3-s0"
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
    world.cfg["run_dir"] = str(world.tmp_path / "straight")
    train(world, "b3")
    straight = read_rows(world.tmp_path / "straight" / "metrics.jsonl")
    for key in ("loss_ppo", "value_loss", "grad_norm_preclip", "kl_to_pi_K", "reward_mean", "clip_frac"):
        assert resumed[1][key] == pytest.approx(straight[1][key], rel=1e-6), key
    for sub in (f"adapters/step_{K + 2:04d}", f"critic/step_{K + 2:04d}"):
        a, b = _tensors(run / sub), _tensors(world.tmp_path / "straight" / sub)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), sub


# -------------------------------------------------------------------------------- identity and refusals


def test_a_run_dir_never_holds_another_branch_seed_or_trunk(world):
    run, _ = train(world, "b2", steps=1)
    for change in ({"phaseB": {"branch": "b4"}}, {"train": {"seed": 1}}, {"train": {"teacher_thinking": True}}):
        cfg = copy.deepcopy(world.cfg)
        cfg["phaseB"]["branch"] = "b2"
        cfg["run_dir"] = str(run)
        for section, values in change.items():
            cfg[section].update(values)
        with pytest.raises(train_opsd.ResumeError, match="holds Phase B branch b2 of trunk van-s0"):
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
    for key, value in (("branch", "b4"), ("seed", 1), ("fork_step", 3), ("trunk", "van-s1"),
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
    cfg = copy.deepcopy(world.cfg)
    cfg["phaseB"].update(branch="b2", steps=2)
    train_ppo.train(cfg, allow_env_change=True)
    history = runmeta.read_run_meta(run)["stages"]["phaseB"]["resume_history"]
    assert [h["start_step"] for h in history] == [K, K + 1] and history[0]["env"] == session("2.8.0+rocm6.4")
    assert history[1]["allow_env_change"] and history[1]["env_changes"] == ["torch: 2.8.0+rocm6.4 -> 2.9.0+rocm6.4"]
    assert train_ppo.build_parser().parse_args(["--branch", "b2", "--seed", "0", "--allow_env_change"]).allow_env_change


def test_probe64_D_is_measured_on_the_shared_probe_file(world):
    tok, rows = StubChatTokenizer(), []
    for k, ex in enumerate(POOL[:3]):
        teacher = prompts.teacher_messages(ex["question"], ex["solution"])
        rows.append({"prompt_id": ex["id"], "sample_idx": 0,
                     "student_prompt_ids": prompts.encode(prompts.student_messages(ex["question"]), tok),
                     "teacher_prompt_ids": prompts.encode(teacher, tok), "completion_token_ids": [60 + k, 61, 62, EOS],
                     "source": ex["source"], "level": ex["level"],
                     "teacher_prompt_ids_thinking": prompts.encode(teacher, tok, thinking=True)})
    manifest = {"prompt_ids": [r["prompt_id"] for r in rows], "seed": 0, "sample_idx": 0,
                "model_revision": world.cfg["model"]["revision"], "prompt_fingerprint": prompts.prompt_fingerprint()}
    path = world.tmp_path / "probe64.parquet"
    load_script("build_probe").write(rows, manifest, path)
    world.cfg["train"]["probe_file"] = str(path)  # operational: the trunk's settings still match
    run, _ = train(world, "b4")
    metrics = read_rows(run / "metrics.jsonl")
    assert [r["probe64_D"] is not None for r in metrics] == [True, False]  # with probe_D, at policy step K
    assert metrics[0]["probe64_D"] > 0 and metrics[0]["probe64_D"] != metrics[0]["probe_D"]
    info = runmeta.read_run_meta(run)["stages"]["phaseB"]["phaseB"]["probe_file"]
    assert info["sha256"] == runmeta.file_sha256(path) and info["n_prompts"] == 3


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
    cfg = copy.deepcopy(world.cfg)
    cfg["phaseB"]["branch"] = "b1"
    cfg["train"]["lr"] = 2.0e-3  # not the trunk's settings
    with pytest.raises(train_ppo.TrunkError, match="other Phase A settings"):
        train_ppo.train(cfg)
    assert train_ppo.main(["--branch", "b1", "--seed", "0", "--allow_dirty", "train.lr=2.0e-3",
                           f"phaseB.trunk_root={world.cfg['phaseB']['trunk_root']}"]) == 2


# ----------------------------------------------------------------------------------------------- the pilot


def test_the_pilot_runs_its_steps_without_pushing_or_evaluating_and_projects(world, capsys, monkeypatch):
    pushes = []
    monkeypatch.setattr(train_opsd.Hub, "push", lambda self, *a, **k: pushes.append(self.repo) or 0.0)
    cfg = copy.deepcopy(world.cfg)
    cfg["phaseB"].update(branch="b4", steps=40)
    cfg["phaseB"]["pilot"]["steps"] = 2
    cfg["phaseB"]["warmup_rollout_steps"] = [60, 69]
    train_ppo.train(cfg, pilot=True, hours=10.0, hf_repo="me/runs")
    run = world.runs / "phaseB_pilot" / "b4-s0"
    report = json.loads((run / "pilot_report.json").read_text(encoding="utf-8"))
    rows = read_rows(run / "metrics.jsonl")
    assert report["steps"] == [K + 1, K + 2] and len(rows) == 2 and world.fakes.evals == []
    t = sum(r["wall_seconds"] for r in rows) / 2
    assert report["t_step_s"] == pytest.approx(t)
    assert report["projected_hours"] == pytest.approx(8 * 40 * t * 1.15 / 3600)
    fit = min(int(10.0 * 3600 // (8 * t * 1.15)), 60 - K)
    assert report["largest_n_b"] == (fit if fit >= 30 else None)
    assert report["C_b"] == rows[0]["C_b"] and report["rho_dev_mean"][0] == 0.0
    assert report["alpha"] == [0.5, 1.0]  # ramp_steps 2
    gap = (rows[0]["sampler_gap"] + rows[1]["sampler_gap"]) / 2
    assert report["sampler_gap_mean"] == pytest.approx(gap)
    assert report["sampler_gap_stop"] == pytest.approx(max(0.05, 4.0 * gap))  # for configs/phaseB.yaml
    policy, critic = report["adapters"]["policy"], report["adapters"]["critic"]
    assert policy["sha256"] == rollout.adapter_sha256(world.trunk / "fork_step0002" / "adapter")
    assert policy["kl_to_pi_K_at_fork"] == 0.0 and policy["vllm_first_adapter_is_the_fork_file"] is True
    assert (critic["source"], critic["adapter"], critic["lr"]) == ("fresh", "v", LR)
    trip = report["checkpoint_round_trip"]
    assert trip["ok"] and trip["step"] == K + 2 and trip["identity"] == "accepted" and trip["differences"] == []
    assert set(pushes) <= {None}  # no push from a pilot
    out = capsys.readouterr().out
    for text in ("Phase B pilot", "projected: 8 runs x 40 steps", "C_b", "alpha per step", "policy adapter 'default'",
                 "critic adapter 'v'", "saved and loaded back through the resume path", ": identical",
                 "train.sampler_gap_stop", "constraints/rocm-phaseB.txt"):
        assert text in out, text


def test_a_pilot_stopped_early_still_reports_what_it_measured(world, capsys):
    world.cfg["train"]["sampler_gap_stop"] = 0.05  # the fake engine's gap is ~5 nats: the first step stops
    cfg = copy.deepcopy(world.cfg)
    cfg["phaseB"].update(branch="b2", steps=40, warmup_rollout_steps=[60, 69])
    with pytest.raises(train_opsd.EarlyStopped):
        train_ppo.train(cfg, pilot=True)
    run = world.runs / "phaseB_pilot" / "b2-s0"
    report = json.loads((run / "pilot_report.json").read_text(encoding="utf-8"))
    assert report["stopped"]["reason"] == "sampler_gap" and report["checkpoint_round_trip"] is None
    assert report["sampler_gap_mean"] == pytest.approx(report["stopped"]["value"])
    assert report["sampler_gap_stop"] == pytest.approx(4.0 * report["stopped"]["value"])
    assert report["alpha"] == [0.5] and report["adapters"]["policy"]["kl_to_pi_K_at_fork"] == 0.0
    assert report["adapters"]["policy"]["vllm_first_adapter_is_the_fork_file"] is True
    assert report["adapters"]["critic"]["source"] == "sideways" and report["C_b"] is None  # stopped before C_b
    assert runmeta.read_run_meta(run)["stages"]["phaseB"]["pilot_report"]["stopped"]["reason"] == "sampler_gap"
    assert "STOPPED: sampler_gap" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------- config and pins


# (branch, seed) -> train_ppo.config_hash of configs/phaseB.yaml: a resume state must match it
PHASE_B = {("b1", 0): "bfbd79762031976a", ("b2", 0): "0556d6183a15eea6", ("b3", 0): "d38d14e6eb129044",
           ("b4", 0): "0d28a18958f1f87c", ("b1", 1): "50a3d5d6005a860a", ("b2", 1): "57346a9edb287446",
           ("b3", 1): "2bae7bcd3db98f9a", ("b4", 1): "7553d0d2d767e62a"}


def test_phase_b_continues_the_vanilla_trunks_settings_and_keeps_every_existing_pin():
    from test_config_pins import CRITIC, PHASE_A

    for seed in (0, 1):
        cfg = load_config("configs/phaseB.yaml", [f"train.seed={seed}"])
        train_ppo.validate_config(cfg)
        part = train_ppo.phase_a_part(cfg)
        _, chash, chash_v1 = PHASE_A[f"van-s{seed}"]
        assert (train_opsd.config_hash(part), train_opsd.config_hash_v1(part)) == (chash, chash_v1)
        assert train_ppo.trunk_name(cfg) == f"van-s{seed}"
    assert train_critic.config_hash(load_config("configs/critic.yaml")) == CRITIC
    hashes = {(b, seed): train_ppo.config_hash(load_config("configs/phaseB.yaml", [f"phaseB.branch={b}",
                                                                                  f"train.seed={seed}"]))
              for b, seed in PHASE_B}
    assert hashes == PHASE_B  # the branch and the seed are part of it
    base = load_config("configs/phaseB.yaml")
    same = load_config("configs/phaseB.yaml", ["phaseB.steps=30", "phaseB.eval_every=5", "phaseB.pilot.runs=4",
                                               "engine.gpu_memory_utilization=0.5", "train.micro_batch_tokens=4096"])
    assert train_ppo.config_hash(same) == train_ppo.config_hash(base)  # operational
    other = load_config("configs/phaseB.yaml", ["phaseB.ppo.clip_eps=0.1"])
    assert train_ppo.config_hash(other) != train_ppo.config_hash(base)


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
                            ("phaseB.ppo.gamma=0.99", "gamma"), ("phaseB.pilot.gap_stop_factor=0", "gap_stop")]:
        with pytest.raises(ConfigError, match=match):
            train_ppo.validate_config(load_config("configs/phaseB.yaml", [override]))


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
