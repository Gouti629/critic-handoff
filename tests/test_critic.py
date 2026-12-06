"""The sideways critic on CPU: a tiny Qwen3 + PEFT ValueModel, conftest's fake vLLM engine and grader, and a local
directory standing in for the Hub (hub_sync.py's own code runs against it). No GPU, no network."""

from __future__ import annotations

import contextlib
import fnmatch
import json
import math
import random
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pq = pytest.importorskip("pyarrow.parquet")

from conftest import FakeEngine, FakeGradingPool, install_fake_vllm, load_script, make_tiny_qwen3  # noqa: E402
from critic_handoff import data, grading, losses, rollout, runmeta, scoring, stats, train_critic, train_opsd  # noqa: E402
from critic_handoff.config import ConfigError, load_config, resolve_path, revisions  # noqa: E402
from critic_handoff.critic import ValueModel, backbone  # noqa: E402
from critic_handoff.train_opsd import read_rows  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROMPTS = [[5, 6, 7], [8, 9, 10, 11, 12, 13], [14, 15]]
COMPLETIONS = [[20, 21, 22, 23], [24], [25, 26, 27, 28, 29, 30]]
REWARDS = [1.0, 0.0, 1.0]


def lora_config_for(targets, r: int = 4):
    from peft import LoraConfig

    return LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules=list(targets), bias="none",
                      task_type="CAUSAL_LM")


def lora_config(r: int = 4):
    return lora_config_for(TARGETS, r)


def fresh_critic(model=None, *, seed: int = 1, bias: float = 0.483, r: int = 4) -> ValueModel:
    return ValueModel.create(model if model is not None else make_tiny_qwen3(), lora_config(r), seed=seed,
                             head_bias=bias)


def randomize(vm: ValueModel, scale: float = 0.3, seed: int = 0) -> None:
    """Non-zero LoRA B and head weight: V then depends on the hidden states and the adapter gets gradients."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for key, p in vm._state.items():
            if ".lora_B" in key:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)
        vm.head.weight.copy_(torch.randn(vm.head.weight.shape, generator=g, dtype=vm.head.weight.dtype) * scale)


def make_items(n_prompts: int = 4, rollouts: int = 2, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for i in range(n_prompts):
        prompt = [rng.randint(5, 95) for _ in range(rng.randint(2, 9))]
        for _ in range(rollouts):
            completion = [rng.randint(5, 95) for _ in range(rng.randint(1, 8))]
            items.append({"prompt_id": f"p{i}", "student_prompt_ids": prompt, "completion_token_ids": completion,
                          "reward": rng.randint(0, 1),
                          "r": np.asarray([rng.gauss(0, 1) for _ in completion], dtype=np.float32)})
    return items


def opt_cfg(warmup: int = 0) -> dict:
    return {"critic": {"head_lr_mult": 10, "betas": [0.9, 0.999], "eps": 1.0e-8, "weight_decay": 0.0,
                       "warmup_steps": warmup}}


def budget(tokens: int = 10**6) -> train_critic.TokenBudget:
    return train_critic.TokenBudget(tokens, 1)


# ------------------------------------------------------------------------------------- 1-2. the forward


def test_v_s0_is_the_head_on_the_last_prompt_tokens_final_norm_hidden_state():
    vm = fresh_critic()
    randomize(vm)
    prompt, completion = PROMPTS[1], COMPLETIONS[2]
    P, T = len(prompt), len(completion)
    captured = {}
    hook = backbone(vm.model).norm.register_forward_hook(lambda module, args, out: captured.update(h=out.detach()))
    with torch.no_grad(), vm.activated():
        vm.model(input_ids=torch.tensor([prompt + completion]))  # the full model, adapter "v" on
    hook.remove()
    h = captured["h"][0]  # (P + T, hidden): the final norm's output
    w, b = vm.head.weight[0].detach(), vm.head.bias[0].detach()

    V, mask = vm.values([prompt], [completion])
    assert V.dtype == torch.float32 and mask.all()
    torch.testing.assert_close(V[0], h[P - 1 : P - 1 + T] @ w + b, rtol=1e-5, atol=1e-6)  # V(s_t) <- position t-1
    torch.testing.assert_close(vm.state_values([prompt])[0], h[P - 1] @ w + b, rtol=1e-5, atol=1e-6)  # last prompt tok
    # completion_logits reads the same positions: its column t is the LM head on the hidden state V(s_t) uses
    with torch.no_grad(), vm.activated():
        logits, _ = scoring.completion_logits(vm.model, [prompt], [completion])
    lm_head = scoring._base_model(vm.model).get_output_embeddings()
    torch.testing.assert_close(logits[0], lm_head(h[P - 1 : P - 1 + T]), rtol=1e-5, atol=1e-5)


def test_values_are_padding_invariant_and_the_checkpointed_forward_agrees():
    vm = fresh_critic()
    randomize(vm)
    V, mask = vm.values(PROMPTS, COMPLETIONS)  # prompts left-padded to 6, completions right-padded to 6
    assert mask.tolist() == [[True] * 4 + [False] * 2, [True] + [False] * 5, [True] * 6]
    for i, (prompt, completion) in enumerate(zip(PROMPTS, COMPLETIONS)):
        alone, _ = vm.values([prompt], [completion])
        torch.testing.assert_close(V[i, : len(completion)], alone[0], rtol=1e-5, atol=1e-6)
    with vm.activated():
        with_grad, _ = vm.values(PROMPTS, COMPLETIONS, grad=True)  # train mode: gradient checkpointing
    torch.testing.assert_close(with_grad.detach()[mask], V[mask], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(vm.state_values(PROMPTS), V[:, 0], rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------------------- 3-4. the loss, exactly


def test_micro_batching_is_exact_against_a_float64_reference(monkeypatch):
    from transformers.models.qwen3 import modeling_qwen3

    def rms_norm_in_input_dtype(self, hidden_states):  # Qwen3RMSNorm upcasts to float32 even for a float64 model
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))

    monkeypatch.setattr(modeling_qwen3.Qwen3RMSNorm, "forward", rms_norm_in_input_dtype)
    vm = fresh_critic(make_tiny_qwen3().double())
    for p in vm.parameters():
        p.data = p.data.double()
    randomize(vm)
    items = make_items(n_prompts=3, rollouts=2, seed=4)
    params = vm.parameters()

    def grads(fn):
        for p in params:
            p.grad = None
        loss = fn()
        return loss, [p.grad.clone() for p in params]

    def reference():  # one batched forward, autograd through the plain masked MSE
        with vm.activated():
            V, mask = vm.values([it["student_prompt_ids"] for it in items],
                                [it["completion_token_ids"] for it in items], grad=True)
            R = torch.tensor([float(it["reward"]) for it in items], dtype=torch.float64)
            loss = ((V - R[:, None])[mask] ** 2).sum() / mask.sum()
            loss.backward()
        return float(loss.detach())

    def split(max_tokens):
        with vm.activated():
            _, sse, n, _ = train_critic._minibatch_backward(vm, items, max_tokens)
        losses.normalize_grads(params, n)
        return sse / n

    three = next(b for b in range(1, 400) if len(train_critic.micro_batches(items, b)) == 3)
    ref_loss, ref = grads(reference)
    one_loss, one = grads(lambda: split(10**6))
    three_loss, split3 = grads(lambda: split(three))
    assert len(train_critic.micro_batches(items, 10**6)) == 1
    assert one_loss == pytest.approx(ref_loss, rel=1e-12) and three_loss == pytest.approx(ref_loss, rel=1e-12)
    for a, b, c in zip(ref, one, split3):
        torch.testing.assert_close(b, a, rtol=1e-10, atol=1e-14)
        torch.testing.assert_close(c, a, rtol=1e-10, atol=1e-14)
    assert any(float(g.abs().sum()) > 0 for g in ref[: len(vm.adapter_parameters())])  # the adapter learns too


def test_value_loss_is_the_masked_mse_and_masked_positions_get_exactly_zero_gradient():
    nan, inf = float("nan"), float("inf")
    V = torch.tensor([[0.2, 0.5, nan], [0.9, inf, -1.0]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    sse, n = losses.value_loss(V, mask, torch.tensor([1.0, 0.0]))
    assert n == 3 and float(sse.detach()) == pytest.approx((0.2 - 1) ** 2 + (0.5 - 1) ** 2 + 0.9**2)
    (sse / n).backward()
    torch.testing.assert_close(V.grad, torch.tensor([[2 * (0.2 - 1) / 3, 2 * (0.5 - 1) / 3, 0.0], [2 * 0.9 / 3, 0, 0]]))
    assert torch.equal(V.grad[~mask], torch.zeros(3))  # exactly 0, also where V is nan or inf
    per_position = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    assert float(losses.value_loss(V.detach(), mask, per_position)[0]) == pytest.approx(float(sse.detach()))
    with pytest.raises(ValueError):
        losses.value_loss(V, mask[:, :2], torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError):
        losses.value_loss(V, mask, torch.zeros(2, 2))

    # through the critic: a non-finite hidden state at a padded position never reaches the head's gradient
    vm = fresh_critic()
    randomize(vm)
    real = vm._hidden

    def poisoned(kwargs):
        h = real(kwargs)
        return torch.where(kwargs["attention_mask"].bool()[..., None], h, torch.full_like(h, nan))

    vm._hidden = poisoned
    with vm.activated():
        values, m = vm.values(PROMPTS, COMPLETIONS, grad=True)
        losses.value_loss(values, m, torch.tensor(REWARDS))[0].backward()
    assert all(bool(torch.isfinite(p.grad).all()) for p in vm.parameters())


# ------------------------------------------------------------------------------ 5-6. adapters and init


def test_training_v_leaves_the_base_and_a_coresident_pi_adapter_bit_identical():
    from peft import get_peft_model

    model = get_peft_model(make_tiny_qwen3(), lora_config(), adapter_name="pi")
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B.pi." in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)

    def logits(base: bool = False):
        with torch.no_grad(), (model.disable_adapter() if base else contextlib.nullcontext()):
            return scoring.completion_logits(model, PROMPTS, COMPLETIONS)[0]

    base_before, pi_before = logits(base=True), logits()
    assert not torch.equal(base_before, pi_before)
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if ".v." not in n}
    pi_flags = {n: p.requires_grad for n, p in model.named_parameters() if ".pi." in n}

    vm = ValueModel.create(model, lora_config(), seed=1, head_bias=0.483)
    assert model.active_adapters == ["pi"]
    v_before = {k: p.detach().clone() for k, p in vm._state.items()}
    optimizer, scheduler = train_critic.make_optimizer(opt_cfg(), vm, 1.0e-2)
    for step in range(3):
        train_critic.train_on_items(vm, optimizer, scheduler, make_items(seed=step), grad_clip=1.0, minibatches=2,
                                    seed=step, budget=budget())

    assert model.active_adapters == ["pi"]  # switched back after every minibatch
    assert torch.equal(logits(base=True), base_before)  # base model outputs (adapters disabled)
    assert torch.equal(logits(), pi_before)  # the policy adapter's outputs
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if ".v." not in n)  # base + pi weights
    assert {n: p.requires_grad for n, p in model.named_parameters() if ".pi." in n} == pi_flags
    assert any(not torch.equal(p, v_before[k]) for k, p in vm._state.items() if ".lora_B" in k)  # "v" did train
    with pytest.raises(RuntimeError, match="activated"):  # "pi" is active: a training forward must activate "v"
        vm.values(PROMPTS, COMPLETIONS, grad=True)


def test_a_fresh_critic_predicts_the_head_bias_everywhere():
    vm = fresh_critic(bias=0.483)
    V, mask = vm.values(PROMPTS, COMPLETIONS)
    expected = torch.tensor(0.483, dtype=torch.float32)
    assert bool((V[mask] == expected).all()) and bool((vm.state_values(PROMPTS) == expected).all())
    assert all(p.dtype == torch.float32 and p.requires_grad for p in vm.parameters())
    assert all(bool((p == 0).all()) for k, p in vm._state.items() if ".lora_B" in k)
    assert not any(p.requires_grad for n, p in vm.model.named_parameters() if "lora_" not in n)
    assert vm.head.weight.abs().sum() == 0
    train_critic.check_fresh_critic(vm, make_items(), 0.483)
    same, other = fresh_critic(seed=1), fresh_critic(seed=2)  # the seed draws A
    assert all(torch.equal(p, same._state[k]) for k, p in vm._state.items())
    assert not all(torch.equal(p, other._state[k]) for k, p in vm._state.items() if ".lora_A" in k)


def test_checkpoints_keep_peft_keys_and_load_next_to_a_policy_adapter(tmp_path):
    from peft import PeftModel, get_peft_model
    from safetensors.torch import load_file

    vm = fresh_critic()
    randomize(vm)
    vm.save(tmp_path / "ckpt")
    keys = set(load_file(str(tmp_path / "ckpt" / "adapter_model.safetensors")))
    # PEFT's key format; ".v_proj" intact (PEFT's own state-dict helper would strip ".v" from it too)
    assert any(k.endswith(".self_attn.v_proj.lora_A.weight") for k in keys)
    assert not any(".lora_A.v." in k or "self_attn_proj" in k for k in keys)
    want, _ = vm.values(PROMPTS, COMPLETIONS)

    pi_model = get_peft_model(make_tiny_qwen3(), lora_config(), adapter_name="pi")
    pi_before = {n: p.detach().clone() for n, p in pi_model.named_parameters() if ".pi." in n}
    loaded = ValueModel.from_dir(pi_model, tmp_path / "ckpt")
    got, mask = loaded.values(PROMPTS, COMPLETIONS)
    torch.testing.assert_close(got[mask], want[mask], rtol=1e-6, atol=1e-7)
    assert pi_model.active_adapters == ["pi"]
    assert all(torch.equal(p, pi_before[n]) for n, p in pi_model.named_parameters() if ".pi." in n)

    other = fresh_critic(seed=9)
    other.load(tmp_path / "ckpt")  # the resume path
    assert torch.equal(other.values(PROMPTS, COMPLETIONS)[0][mask], want[mask])
    peft_loaded = PeftModel.from_pretrained(make_tiny_qwen3(), str(tmp_path / "ckpt"), adapter_name="v")
    params = dict(peft_loaded.named_parameters())
    assert all(torch.equal(params[n], p) for n, p in vm.model.named_parameters() if ".v." in n)  # PEFT reads it
    with pytest.raises(RuntimeError, match="shape"):  # another LoRA rank: same keys, other shapes
        fresh_critic(r=8).load(tmp_path / "ckpt")
    with pytest.raises(RuntimeError, match="do not match"):  # another layout: other keys
        ValueModel.create(make_tiny_qwen3(), lora_config_for(["q_proj"]), seed=0, head_bias=0.0).load(
            tmp_path / "ckpt")


# ------------------------------------------------------------------------------- 7-8. pure statistics


def test_td_deltas_telescope_to_R_minus_V_s0():
    rng = np.random.default_rng(0)
    for T in (1, 2, 7, 50):
        v, R = rng.normal(size=T), float(rng.integers(0, 2))
        d = stats.td_deltas(v, R)
        assert d.shape == (T,) and d.sum() == pytest.approx(R - v[0], abs=1e-12) and d[-1] == pytest.approx(R - v[-1])
    vm = fresh_critic()
    randomize(vm)
    V, _ = vm.values(PROMPTS, COMPLETIONS)
    for i, (completion, R) in enumerate(zip(COMPLETIONS, REWARDS)):
        v = V[i, : len(completion)].double().numpy()
        assert stats.td_deltas(v, R).sum() == pytest.approx(R - v[0], abs=1e-12)


def test_explained_variance_noise_ceiling_and_spearman():
    t = np.array([0.0, 0.25, 0.5, 1.0])
    assert stats.explained_variance(t, t) == 1.0
    assert stats.explained_variance(t, np.full(4, t.mean())) == pytest.approx(0.0, abs=1e-12)
    assert stats.explained_variance(t, np.full(4, 0.9)) == pytest.approx(0.0, abs=1e-12)  # any constant
    assert stats.explained_variance([1.0, 1.0], [0.0, 1.0]) is None and stats.explained_variance([1.0], [1.0]) is None

    rng = np.random.default_rng(0)
    p, n = rng.beta(2, 2, size=50_000), 8
    p_hat = rng.binomial(n, p) / n
    ceiling = stats.binomial_noise_ceiling(p_hat, n)
    assert ceiling == pytest.approx(1 - np.mean(p * (1 - p) / n) / p_hat.var(), abs=0.01)  # 1 - noise / total
    assert stats.explained_variance(p_hat, p) == pytest.approx(ceiling, abs=0.01)  # what V = p would score
    assert stats.binomial_noise_ceiling([0.5, 0.5], 8) is None
    with pytest.raises(ValueError):
        stats.binomial_noise_ceiling(p_hat, 1)

    x = np.arange(10.0)
    assert stats.spearman(x, x**3) == pytest.approx(1.0) and stats.spearman(x, -x) == pytest.approx(-1.0)
    assert stats.spearman([1, 2, 2, 3], [1, 3, 2, 4]) == pytest.approx(4.5 / math.sqrt(4.5 * 5))  # tied ranks averaged
    assert stats.spearman([1, 1, 1], [1, 2, 3]) is None


def test_position_bins_relative_bins_and_calibration():
    idx, labels = stats.position_bins([0, 1, 15, 16, 63, 64, 255, 256, 1023, 1024, 2047, 2048, 2049],
                                      [0, 1, 16, 64, 256, 1024, 2048])
    assert labels == ["[0]", "[1,16)", "[16,64)", "[64,256)", "[256,1024)", "[1024,2048]"]
    assert idx.tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, -1]
    rel, rel_labels = stats.relative_bins([0, 5, 9, 0], [10, 10, 10, 1], 10)
    assert rel.tolist() == [0, 5, 9, 0] and rel_labels[0] == "[0.0,0.1)" and len(rel_labels) == 10
    cal = stats.calibration(np.arange(20.0) / 20, np.arange(20.0) / 20 + 0.1, 10)
    assert len(cal["bins"]) == 10 and all(b["n"] == 2 for b in cal["bins"])
    assert cal["mean_abs_gap"] == pytest.approx(0.1)


# --------------------------------------------------------------------------- 9-10. data and the split


def test_validation_split_is_seeded_per_step_and_keeps_every_prompt_whole():
    items = [{"prompt_id": f"p{i}", "sample_idx": j} for i in range(32) for j in range(4)]
    train, val = train_critic.split_validation(items, 7, 0, 3)
    val_ids = {it["prompt_id"] for it in val}
    assert len(val_ids) == 3 and len(val) == 12 and len(train) == 116
    assert not val_ids & {it["prompt_id"] for it in train}  # all 4 rollouts of a prompt on one side
    assert train_critic.split_validation(items, 7, 0, 3) == (train, val)  # deterministic
    other_steps = [{it["prompt_id"] for it in train_critic.split_validation(items, s, 0, 3)[1]} for s in range(8, 12)]
    assert any(ids != val_ids for ids in other_steps)  # a stream per step
    assert {it["prompt_id"] for it in train_critic.split_validation(items, 7, 1, 3)[1]} != val_ids  # per trunk seed
    with pytest.raises(ValueError, match="cannot hold out"):
        train_critic.split_validation(items[:12], 0, 0, 3)


def test_rollout_files_load_with_r_and_a_heldout_prompt_is_refused(tmp_path, phase_a_cfg):
    trunk = write_trunk(tmp_path / "phaseA" / "van-s0", phase_a_cfg, steps=[0], leak_id="gsm8k-train-900")
    items = train_critic.load_rollout_step(trunk / "rollouts" / "step_0000.parquet", 0)
    assert len(items) == 32 and all(len(it["r"]) == len(it["completion_token_ids"]) for it in items)
    row = pq.read_table(trunk / "rollouts" / "step_0000.parquet").to_pylist()[5]
    np.testing.assert_allclose(items[5]["r"], np.subtract(row["teacher_logprob_sampled"],
                                                          row["student_logprob_sampled"]), rtol=1e-6)
    with pytest.raises(train_critic.HeldoutLeakError, match="gsm8k-train-900"):
        train_critic.check_no_heldout_leak({0: items}, {"gsm8k-train-900", "gsm8k-train-901"})
    with pytest.raises(ValueError, match="expected 1"):
        train_critic.load_rollout_step(trunk / "rollouts" / "step_0000.parquet", 1)


# -------------------------------------------------------------------------------- training mechanics


def test_train_on_items_reports_online_metrics_from_before_each_update(monkeypatch):
    vm = fresh_critic(bias=0.483)
    items = make_items(n_prompts=4, rollouts=2)
    optimizer, scheduler = train_critic.make_optimizer(opt_cfg(warmup=4), vm, 1.0e-2)
    seen = {}
    real = train_critic.online_metrics
    monkeypatch.setattr(train_critic, "online_metrics", lambda its, vals: seen.update(values=vals) or real(its, vals))
    m = train_critic.train_on_items(vm, optimizer, scheduler, items, grad_clip=1.0, minibatches=4, seed=3,
                                    budget=budget())
    groups = train_critic.prompt_minibatches(items, 4, 3)
    assert [len(g) for g in groups] == [2, 2, 2, 2]  # 4 prompts x 2 rollouts: a prompt per minibatch
    first, rest = groups[0], [i for g in groups[1:] for i in g]
    assert all(bool((seen["values"][i] == np.float32(0.483)).all()) for i in first)  # computed before any update
    assert all(not bool((seen["values"][i] == np.float32(0.483)).all()) for i in rest)  # after earlier updates
    assert m["n_optimizer_steps"] == 4 == len(m["grad_norm_preclip"]) and m["n_rollouts"] == 8
    assert m["lr"] == pytest.approx([2.5e-3, 5.0e-3, 7.5e-3, 1.0e-2]) and m["lr_head"] == pytest.approx(0.1)
    assert m["ev_token"] is not None and m["ev_v0"] is not None and m["loss"] > 0
    assert m["h5_n_seq"] > 0 and -1 <= m["h5_spearman_pooled"] <= 1
    assert m["n_input_tokens"] == train_critic.n_input_tokens(items)


def test_minibatches_hold_whole_prompts_so_every_online_v_precedes_any_update_on_its_prompt(monkeypatch):
    items = make_items(n_prompts=7, rollouts=4, seed=4)
    random.Random(1).shuffle(items)  # a prompt's rollouts need not be next to each other
    groups = train_critic.prompt_minibatches(items, 4, 11)
    assert sorted(i for g in groups for i in g) == list(range(len(items)))  # every rollout exactly once
    prompts_of = [{items[i]["prompt_id"] for i in g} for g in groups]
    assert sum(map(len, prompts_of)) == len(set().union(*prompts_of)) == 7  # no prompt spans two minibatches
    assert [len(p) for p in prompts_of] == [2, 2, 2, 1]  # np.array_split of the 7 shuffled prompts
    assert all(len(g) == 4 * len(p) for g, p in zip(groups, prompts_of))  # each with all 4 of its rollouts
    reordered = items[::-1]
    assert [{reordered[i]["prompt_id"] for i in g} for g in train_critic.prompt_minibatches(reordered, 4, 11)] == \
        prompts_of  # the seed decides, not the items' order
    assert any([{items[i]["prompt_id"] for i in g} for g in train_critic.prompt_minibatches(items, 4, s)] !=
               prompts_of for s in range(12, 16))

    # train_on_items: record, for every forward, its prompts and the updates already made; for every update, the
    # prompts whose gradients it applies (those forwarded since the previous update)
    pid_of = {tuple(it["student_prompt_ids"]): it["prompt_id"] for it in items}
    assert len(pid_of) == 7
    vm = fresh_critic()
    randomize(vm)
    optimizer, scheduler = train_critic.make_optimizer(opt_cfg(), vm, 1.0e-2)
    forwards, updates, pending, v_at_forward = [], [], set(), {}
    real_values = vm.values

    def values(prompts, completions, grad=False):
        V, mask = real_values(prompts, completions, grad=grad)
        pids = {pid_of[tuple(p)] for p in prompts}
        forwards.append((pids, len(updates)))
        pending.update(pids)
        Vn = V.detach().float().numpy()
        for j, (p, c) in enumerate(zip(prompts, completions)):
            v_at_forward[(tuple(p), tuple(c))] = Vn[j, : len(c)].copy()
        return V, mask

    def before_update(opt, args, kwargs):  # optimizer step pre-hook
        updates.append(set(pending))
        pending.clear()

    vm.values = values
    optimizer.register_step_pre_hook(before_update)
    seen, real_metrics = {}, train_critic.online_metrics
    monkeypatch.setattr(train_critic, "online_metrics",
                        lambda its, vals: seen.update(values=vals) or real_metrics(its, vals))
    m = train_critic.train_on_items(vm, optimizer, scheduler, items, grad_clip=1.0, minibatches=4, seed=11,
                                    budget=budget(64))

    assert updates == prompts_of and m["n_optimizer_steps"] == m["n_minibatches"] == 4  # an update per minibatch
    assert len(forwards) > len(groups)  # several micro-batches per minibatch at 64 tokens
    for pids, n_updates_before in forwards:  # every forward comes before any update on its prompts
        assert all(not pids & u for u in updates[:n_updates_before])
    assert len(v_at_forward) == len(items)
    for i, it in enumerate(items):  # and the online metrics use the V of exactly those forwards
        key = (tuple(it["student_prompt_ids"]), tuple(it["completion_token_ids"]))
        np.testing.assert_array_equal(seen["values"][i], v_at_forward[key])


def test_train_on_items_takes_fresh_rollouts_with_fewer_prompts_than_minibatches():
    # B3's warm-up critic trains on freshly generated pi_K rollouts: no teacher pass (r is None), any number of
    # samples per prompt, possibly fewer prompts than minibatches
    items = [{"prompt_id": f"math-train-{p}", "student_prompt_ids": [5 + p, 9, 7 + 2 * p],
              "completion_token_ids": [10 + j + p, 20, 30 + j][: 1 + j % 3], "reward": (p + j) % 2, "r": None}
             for p, n in enumerate([3, 1, 5]) for j in range(n)]
    groups = train_critic.prompt_minibatches(items, 4, 0)
    assert sorted(map(len, groups)) == [1, 3, 5]  # three whole prompts; the empty fourth group is dropped
    vm = fresh_critic()
    optimizer, scheduler = train_critic.make_optimizer(opt_cfg(), vm, 1.0e-2)
    m = train_critic.train_on_items(vm, optimizer, scheduler, items, grad_clip=1.0, minibatches=4, seed=0,
                                    budget=budget())
    assert (m["n_minibatches"], m["n_optimizer_steps"], m["n_rollouts"], m["n_prompts"]) == (3, 3, 9, 3)
    assert m["ev_token"] is not None and m["ev_v0"] is not None and m["loss"] > 0
    assert (m["h5_spearman_pooled"], m["h5_spearman_seq_mean"], m["h5_n_seq"]) == (None, None, 0)
    with pytest.raises(ValueError, match="prompt_id"):
        train_critic.prompt_minibatches([{**items[0], "prompt_id": None}], 4, 0)


def test_out_of_memory_halves_the_budget_and_redoes_the_minibatch_exactly(caplog):
    items = make_items(n_prompts=4, rollouts=2, seed=2)
    first = [items[i] for i in train_critic.prompt_minibatches(items, 2, 0)[0]]  # train_on_items(seed=0)'s first
    big = next(b for b in range(2, 1000) if len(train_critic.micro_batches(first, b)) == 2)

    def run(tokens, oom):
        vm = fresh_critic()
        randomize(vm)
        optimizer, scheduler = train_critic.make_optimizer(opt_cfg(), vm, 1.0e-2)
        if oom:
            real, calls = vm.values, {"n": 0}

            def values(prompts, completions, grad=False):
                calls["n"] += 1
                if grad and calls["n"] == 2:  # the minibatch's 2nd micro-batch, after the 1st one's backward
                    raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
                return real(prompts, completions, grad=grad)

            vm.values = values
        tb = train_critic.TokenBudget(tokens, 1)
        m = train_critic.train_on_items(vm, optimizer, scheduler, items, grad_clip=1.0, minibatches=2, seed=0,
                                        budget=tb)
        return vm, m, tb

    reference, _, _ = run(big // 2, oom=False)
    vm, m, tb = run(big, oom=True)
    assert (tb.tokens, tb.halvings, m["oom_halvings"], m["micro_batch_tokens"]) == (big // 2, 1, 1, big // 2)
    assert "out of memory" in caplog.text
    # the partial gradient of the failed attempt was discarded: identical to training at the halved budget
    assert all(torch.equal(p, q) for p, q in zip(vm.parameters(), reference.parameters()))
    with pytest.raises(RuntimeError, match="min_micro_batch_tokens"):
        train_critic.TokenBudget(16, 9).halve("test")


def test_selection_takes_the_smallest_lr_within_the_tolerance():
    pick = train_critic.select_lr
    assert pick({1e-5: 0.200, 3e-5: 0.180, 1e-4: 0.170}, 0.01)["selected_lr"] == 1e-4
    assert pick({1e-5: 0.200, 3e-5: 0.1715, 1e-4: 0.170}, 0.01)["selected_lr"] == 3e-5  # within 1% of the best
    assert pick({1e-5: 0.1716, 3e-5: 0.1715, 1e-4: 0.170}, 0.01)["selected_lr"] == 1e-5
    assert pick({1e-5: 0.172, 3e-5: None, 1e-4: float("nan")}, 0.01)["selected_lr"] == 1e-5
    with pytest.raises(ValueError):
        pick({1e-5: None}, 0.01)


# ------------------------------------------------------------------------------------------ 12. decision


def test_decision_ladder_and_its_exact_next_commands():
    cfg = load_config("configs/critic.yaml")
    cc = cfg["critic"]

    def decide(ev, k, window, **kw):
        return train_critic.decide(ev, run="van-s0", k=k, window=window, lr=3e-5, cc=cc, hf_repo="me/runs", **kw)

    d = decide(0.20, 50, (0, 49))
    assert (d["decision"], d["rung"], d["next_command"]) == ("PASS", 0, None) and "K=50" in d["message"]
    d = decide(0.199, 50, (0, 49))
    assert d["decision"] == "NEXT_RUNG" and d["next_command"] == (
        "python scripts/train_critic.py --run van-s0 --window 25-49 --k 50 --lrs 3e-05 --hf_repo me/runs")
    assert decide(0.3, 50, (25, 49))["decision"] == "PASS"
    assert decide(0.1, 50, (25, 49))["next_command"].endswith("--window 0-79 --k 80 --lrs 3e-05 --hf_repo me/runs")
    assert decide(0.25, 80, (0, 79))["decision"] == "PASS"
    d = decide(0.15, 80, (0, 79))
    assert (d["decision"], d["critic_bottleneck"], d["next_command"]) == ("PHASE_B_ANYWAY", False, None)
    assert decide(0.05, 80, (0, 79))["critic_bottleneck"] and decide(None, 80, (0, 79))["critic_bottleneck"]
    assert decide(0.5, 50, (0, 9))["decision"] == "NO_DECISION" and decide(0.5, 50, (0, 49), smoke=True)[
        "decision"] == "NO_DECISION"
    # the printed command is a valid invocation that plans the next rung
    args = train_critic.build_parser().parse_args(decide(0.0, 50, (0, 49))["next_command"].split()[2:])
    plan = train_critic.make_plan(cfg, args.run, window=train_critic.parse_window(args.window), k=args.k,
                                  lrs=train_critic.parse_lrs(args.lrs))
    assert (plan.window, plan.k, plan.lrs, args.hf_repo) == ((25, 49), 50, [3e-05], "me/runs")


# ------------------------------------------------------------------------------- config, CLI, guards


def test_critic_config_matches_the_spec_and_the_policy():
    cfg, phase_a = load_config("configs/critic.yaml"), load_config("configs/phaseA.yaml")
    train_critic.validate_config(cfg)
    cc = cfg["critic"]
    assert cfg["lora"] == phase_a["lora"] and cfg["model"] == phase_a["model"]  # the policy's LoRA, same revision
    assert cfg["sampling"] == {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 2048, "seed": 0}
    assert (cc["lrs"], cc["head_lr_mult"], cc["warmup_steps"], cc["grad_clip"]) == ([1e-5, 3e-5, 1e-4], 10, 10, 1.0)
    assert (cc["window"], cc["fork_step"], cc["minibatches_per_step"], cc["val_prompts_per_step"]) == (
        [0, 49], 50, 4, 3)
    assert (cc["micro_batch_tokens"], cc["heldout_samples"], cc["gate_ev"], cc["bottleneck_ev"]) == (
        16384, 8, 0.2, 0.1)
    pool = read_rows(resolve_path("data/filtered_pool.jsonl"))
    assert round(float(np.mean([r["p_hat"] for r in pool])), 3) == cc["head_init_bias"]  # V starts at the pool mean

    plan = train_critic.make_plan(cfg, "van-s0", smoke=True)
    assert (plan.window, plan.lrs, plan.heldout_prompts, plan.heldout_samples) == ((0, 1), [3e-05], 20, 2)
    assert plan.out_dir == resolve_path("runs/critic_smoke/van-s0") and plan.final_step == 2
    assert train_critic.make_plan(cfg, "van-s0", smoke=True, lrs=[1e-4]).lrs == [1e-4]
    assert train_critic.checkpoint_steps((0, 49), 10) == [10, 20, 30, 40, 50]
    assert train_critic.checkpoint_steps((25, 49), 10) == [30, 40, 50]
    assert train_critic.checkpoint_steps((0, 1), 10) == [2]
    with pytest.raises(ValueError, match="before the fork step"):
        train_critic.make_plan(cfg, "van-s0", window=(0, 50))
    for bad, match in [({"lrs": ["1e-5"]}, "1.0e-5"), ({"window": [0, 50]}, "end before"),
                       ({"heldout_samples": 1}, "heldout_samples")]:
        broken = load_config("configs/critic.yaml")
        broken["critic"].update(bad)
        with pytest.raises(ConfigError, match=match):
            train_critic.validate_config(broken)
    assert train_critic.lr_seed(0, 1e-5) == train_critic.derive_seed(0, "critic", 1e-5)  # the spec's seed
    with pytest.raises(SystemExit):
        train_critic.main(["--run", "van-s0", "--window", "49-0"])


def test_dirty_tree_guard_in_both_training_entry_points(monkeypatch):
    monkeypatch.setattr(runmeta, "git_status_lines", lambda root=None: [" M src/critic_handoff/critic.py", "?? x.txt"])
    with pytest.raises(runmeta.DirtyTreeError, match="--allow_dirty"):
        runmeta.require_clean_tree(False)
    assert runmeta.require_clean_tree(True) == [" M src/critic_handoff/critic.py", "?? x.txt"]
    started = []
    monkeypatch.setattr(train_critic, "run_pipeline", lambda *args, **kwargs: started.append("critic"))
    monkeypatch.setattr(train_opsd, "train", lambda *args, **kwargs: started.append("opsd"))
    assert train_critic.main(["--run", "van-s0"]) == 2 and train_opsd.main([]) == 2 and not started
    assert train_critic.main(["--run", "van-s0", "--allow_dirty"]) == 0 and train_opsd.main(["--allow_dirty"]) == 0
    assert started == ["critic", "opsd"]


def test_run_meta_records_the_diff_of_a_dirty_tree(monkeypatch):
    outputs = {("rev-parse", "HEAD"): "c0ffee", ("status", "--porcelain"): " M a.py\n?? b.txt",
               ("rev-parse", "--abbrev-ref", "HEAD"): "main", ("diff", "HEAD", "--stat"): " a.py | 2 +-\n 1 file"}
    monkeypatch.setattr(runmeta, "_git", lambda root, *args: outputs[args])
    info = runmeta.git_info()
    assert info["dirty"] and info["status_porcelain"] == [" M a.py", "?? b.txt"]
    assert info["diff_stat"] == [" a.py | 2 +-", " 1 file"]
    outputs[("status", "--porcelain")] = ""
    assert runmeta.git_info() == {"commit": "c0ffee", "dirty": False, "branch": "main"}


# ----------------------------------------------------------------------------------- the whole pipeline


HELDOUT_IDS = [f"gsm8k-train-{900 + i}" for i in range(6)]


def write_trunk(trunk: Path, cfg, *, steps, n_prompts: int = 8, k: int = 4, leak_id: str | None = None) -> Path:
    """A fake Phase A trunk with the real rollout schema: rollouts/, adapters/step_000K, metrics.jsonl, run_meta."""
    from safetensors.torch import save_file

    rng = random.Random(0)
    for s in steps:
        rows = []
        for p in range(n_prompts):
            pid = leak_id if (leak_id and p == 0) else f"gsm8k-train-{100 * s + p}"
            prompt = [rng.randint(5, 250) for _ in range(rng.randint(3, 12))]
            for j in range(4):
                n = rng.randint(1, 15)
                rows.append({
                    "arm": "van", "seed": 0, "step": s, "prompt_id": pid, "sample_idx": j, "source": "gsm8k",
                    "level": None, "rollout_seed": 1, "student_prompt_ids": prompt,
                    "completion_token_ids": [rng.randint(5, 250) for _ in range(n)], "completion_len": n,
                    "finish_reason": "stop", "truncated": False, "reward": rng.randint(0, 1), "grade_status": "ok",
                    "text": "x", "temperature": 1.0, "sampler_logprobs": [-1.0] * n,
                    "student_logprob_sampled": [rng.gauss(-1, 0.5) for _ in range(n)],
                    "teacher_logprob_sampled": [rng.gauss(-1, 0.5) for _ in range(n)], "D": [0.1] * n,
                    "adapter_id": "a",
                })
        train_opsd._write_parquet(rows, train_opsd.rollout_schema(), trunk / "rollouts" / f"step_{s:04d}.parquet")
    adapter = trunk / "adapters" / f"step_{k:04d}"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    save_file({"w": torch.arange(3.0)}, str(adapter / "adapter_model.safetensors"))
    data.append_jsonl(trunk / "metrics.jsonl", [{"step": s + 1, "rollout_step": s, "n_tokens": 300,
                                                 "n_sequences": 4 * n_prompts} for s in steps])
    runmeta.atomic_write_json(trunk / "run_meta.json", {"stages": {"phaseA": {
        "config": {"model": cfg["model"], "lora": cfg["lora"], "train": {"arm": "van", "seed": 0}}}}})
    return trunk


class LocalHub:
    """hub_sync's HfApi / snapshot_download against a local directory (patterns matched with fnmatch, as the Hub)."""

    def __init__(self, root: Path):
        self.root = root
        self.commits: list[dict] = []

    @staticmethod
    def files(base: Path) -> list[str]:
        return sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()) if base.exists() else []

    def create_repo(self, repo_id, **kwargs):
        self.root.mkdir(parents=True, exist_ok=True)

    def repo_info(self, repo_id, **kwargs):
        return SimpleNamespace(private=True)

    def whoami(self):
        return {"name": "tester"}

    def upload_folder(self, *, folder_path, path_in_repo, ignore_patterns=(), delete_patterns=None, **kwargs):
        base = self.root / path_in_repo
        deleted = [rel for rel in self.files(base) if any(fnmatch.fnmatch(rel, p) for p in delete_patterns or ())]
        for rel in deleted:
            (base / rel).unlink()
        for folder in sorted((d for d in base.rglob("*") if d.is_dir()), key=lambda d: len(d.parts), reverse=True):
            if not any(folder.iterdir()):  # the Hub has no empty folders
                folder.rmdir()
        uploaded = [rel for rel in self.files(Path(folder_path)) if not any(fnmatch.fnmatch(rel, p)
                                                                            for p in ignore_patterns)]
        for rel in uploaded:
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(folder_path) / rel, base / rel)
        self.commits.append({"path_in_repo": path_in_repo, "uploaded": uploaded, "deleted": deleted})

    def snapshot_download(self, *, local_dir, allow_patterns=None, **kwargs):
        for rel in self.files(self.root):
            if allow_patterns is None or any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                (Path(local_dir) / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.root / rel, Path(local_dir) / rel)
        return str(local_dir)


@pytest.fixture
def pipeline(tmp_path, monkeypatch, phase_a_cfg):
    """A tiny critic config on disk, a fake trunk that exists only on a local 'Hub', and in-process stand-ins for
    vLLM, grading, the train pool, the model and every subprocess (hub_sync.py and the held-out child)."""
    import huggingface_hub

    install_fake_vllm(monkeypatch)
    monkeypatch.setattr(grading, "GradingPool", FakeGradingPool)
    monkeypatch.setattr(FakeGradingPool, "instances", [])
    monkeypatch.setattr(scoring, "load_model",
                        lambda cfg, device: make_tiny_qwen3(vocab_size=256, max_position_embeddings=1024))
    engines = []

    def make_llm(cfg, enable_lora=False):
        assert enable_lora and cfg["engine"]["gpu_memory_utilization"] == 0.85
        engines.append(FakeEngine())
        return engines[-1]

    monkeypatch.setattr(rollout, "make_llm", make_llm)
    examples = [{"id": pid, "source": "gsm8k", "level": None, "question": f"Q{i}: what is {i}?", "answer": str(i),
                 "solution": ""} for i, pid in enumerate(HELDOUT_IDS)]
    monkeypatch.setattr(data, "load_train_pool", lambda cfg: (list(examples), {"fingerprint": "tp"}))
    hub = LocalHub(tmp_path / "remote")
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: hub)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub.snapshot_download)
    hub_sync = load_script("hub_sync")
    calls = []

    def fake_call(cmd):
        name, args = Path(cmd[1]).name, list(cmd[2:])
        calls.append((name, args))
        if name == "hub_sync.py":
            return hub_sync.main(args)
        assert name == "train_critic.py" and args[:2] == ["--stage", "heldout"]
        return train_critic.main(args)

    monkeypatch.setattr(subprocess, "call", fake_call)
    runs = tmp_path / "runs"
    config = tmp_path / "critic_test.yaml"
    config.write_text(f"""
base: {resolve_path('configs/critic.yaml').as_posix()}
lora: {{r: 4, alpha: 8}}
critic:
  trunk_root: {(runs / 'phaseA').as_posix()}
  out_root: {(runs / 'critic').as_posix()}
  smoke_root: {(runs / 'critic_smoke').as_posix()}
  window: [0, 3]
  fork_step: 4
  lrs: [1.0e-2, 3.0e-2]
  warmup_steps: 2
  checkpoint_every: 2
  micro_batch_tokens: 160
  min_micro_batch_tokens: 8
  heldout_samples: 4
  heldout_file: {(tmp_path / 'heldout.json').as_posix()}
  ladder: [{{fork_step: 4, window: [0, 3]}}, {{fork_step: 4, window: [2, 3]}}, {{fork_step: 6, window: [0, 5]}}]
  smoke: {{steps: 2, lr: 1.0e-2, heldout_prompts: 3, heldout_samples: 2}}
""", encoding="utf-8")
    cfg = load_config(config)
    (tmp_path / "heldout.json").write_text(json.dumps({
        "math500": ["math500-0"], "gsm8k_test": ["gsm8k-test-0"], "revisions": revisions(cfg),
        "critic_heldout": [{"id": pid, "source": "gsm8k", "level": None, "p_hat": 0.125 * (i + 1)}
                           for i, pid in enumerate(HELDOUT_IDS)]}), encoding="utf-8")
    return SimpleNamespace(cfg=cfg, config=config, runs=runs, hub=hub, calls=calls, engines=engines, tmp_path=tmp_path,
                           args=["--config", str(config), "--run", "van-s0", "--hf_repo", "me/runs", "--allow_dirty"])


def _tensors(ckpt: Path) -> dict:
    from safetensors.torch import load_file

    return {**load_file(str(ckpt / "adapter_model.safetensors")),
            **{f"head.{k}": v for k, v in load_file(str(ckpt / "value_head.safetensors")).items()}}


def _children(p) -> int:
    return sum(name == "train_critic.py" for name, _ in p.calls)


def test_pipeline_resumes_from_the_hub_after_a_disconnect_and_matches_an_uninterrupted_run(pipeline, monkeypatch,
                                                                                            capsys):
    p = pipeline
    write_trunk(p.hub.root / "phaseA" / "van-s0", p.cfg, steps=range(4))  # on the Hub only
    real, count = train_critic.train_on_items, {"n": 0}

    def disconnect_at_step_2(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 3:  # first LR, rollout step 2: right after the step-2 checkpoint
            raise RuntimeError("simulated disconnect")
        return real(*args, **kwargs)

    monkeypatch.setattr(train_critic, "train_on_items", disconnect_at_step_2)
    with pytest.raises(RuntimeError, match="simulated disconnect"):
        train_critic.main(p.args)
    remote = p.hub.root / "critic" / "van-s0"
    assert json.loads((remote / "w0-3" / "lr_0.01" / "resume" / "state.json").read_text())["next_step"] == 2
    assert (remote / "heldout_p4.parquet").is_file() and _children(p) == 1

    shutil.rmtree(p.runs)  # the machine is gone: nothing local survives
    monkeypatch.setattr(train_critic, "train_on_items", real)
    assert train_critic.main(p.args) == 0
    assert _children(p) == 1  # the held-out targets came back from the Hub, not from a new generation
    win = p.runs / "critic" / "van-s0" / "w0-3"
    assert [r["rollout_step"] for r in read_rows(win / "lr_0.01" / "metrics.jsonl")] == [0, 1, 2, 3]
    assert [e["step"] for e in read_rows(win / "lr_0.01" / "evals.jsonl")] == [2, 4]

    # the same final critics as a run that never stopped
    straight_args = [*p.args[:-3], "--allow_dirty", f"critic.out_root={(p.runs / 'straight').as_posix()}"]
    assert train_critic.main(straight_args) == 0
    straight = p.runs / "straight" / "van-s0" / "w0-3"
    for lr in ("lr_0.01", "lr_0.03"):
        a, b = _tensors(win / lr / "checkpoints" / "step_0004"), _tensors(straight / lr / "checkpoints" / "step_0004")
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), lr
        rows_a, rows_b = read_rows(win / lr / "metrics.jsonl"), read_rows(straight / lr / "metrics.jsonl")
        for key in ("loss", "ev_token", "ev_v0", "h5_spearman_pooled", "grad_norm_preclip", "lr"):
            assert [r[key] for r in rows_a] == [r[key] for r in rows_b], (lr, key)

    # outputs
    selection = json.loads((win / "selection.json").read_text())
    report = json.loads((win / "critic_eval.json").read_text())
    selected = train_critic.lr_name(selection["selected_lr"])
    other = ({"lr_0.01", "lr_0.03"} - {selected}).pop()
    assert report["selected_lr"] == selection["selected_lr"] and set(report["lrs_final"]) == {"lr_0.01", "lr_0.03"}
    assert report["n_prompts"] == 6 and report["n_samples"] == 4 and report["n_rollouts"] == 24
    for key in ("EV_heldout", "noise_ceiling", "ev_over_ceiling", "ev_vs_base_p_hat", "token_ev_vs_R"):
        assert key in report
    assert [b["bin"] for b in report["ev_by_position"]["absolute"]][0] == "[0]"
    assert len(report["ev_by_position"]["relative"]) == 10 and report["calibration"]["mean_abs_gap"] is not None
    decision = report["decision"]
    assert decision["decision"] in ("PASS", "NEXT_RUNG") and decision["rung"] == 0
    if decision["decision"] == "NEXT_RUNG":
        assert decision["next_command"].startswith("python scripts/train_critic.py --run van-s0 --window 2-3 --k 4")
    out = capsys.readouterr().out
    assert "DECISION:" in out and "tokens/s" in out
    meta = runmeta.read_run_meta(win)["stages"]["critic"]
    assert meta["status"] == "done" and meta["critic"]["config_hash"] == train_critic.config_hash(p.cfg)
    assert meta["grader_id"] and meta["git"]["commit"] is not None and meta["packages"]["torch"]
    assert runmeta.read_json(win / "timing.json")["critic"]["projections"]

    # the Hub: every LR's final checkpoint, the selected LR's whole history, no other optimizer state
    rw = remote / "w0-3"
    assert (rw / "selection.json").is_file() and (rw / "critic_eval.json").is_file()
    assert sorted(x.name for x in (rw / selected / "checkpoints").iterdir()) == ["step_0002", "step_0004"]
    assert (rw / selected / "resume" / "state.json").is_file()
    assert sorted(x.name for x in (rw / other / "checkpoints").iterdir()) == ["step_0004"]
    assert not list((rw / other).glob("resume/**/*.*"))
    assert not list(p.hub.root.rglob("*.tmp")) and not list(p.hub.root.rglob("adapter_current"))


def test_a_window_holding_a_critic_heldout_prompt_is_refused(pipeline, caplog):
    write_trunk(pipeline.runs / "phaseA" / "van-s0", pipeline.cfg, steps=range(4), leak_id=HELDOUT_IDS[2])
    assert train_critic.main(pipeline.args) == 2
    assert "critic_heldout prompts are in the trunk's rollouts" in caplog.text
    assert not (pipeline.runs / "critic" / "van-s0" / "w0-3" / "lr_0.01").exists() and _children(pipeline) == 0


def test_smoke_mode_runs_one_lr_on_two_steps_and_projects_the_full_grid(pipeline, capsys):
    p = pipeline
    write_trunk(p.hub.root / "phaseA" / "van-s0", p.cfg, steps=range(4))
    assert train_critic.main([*p.args, "--smoke"]) == 0
    smoke = p.runs / "critic_smoke" / "van-s0"
    assert sorted(x.name for x in (smoke / "w0-1").iterdir() if x.is_dir()) == ["lr_0.01"]
    assert pq.read_table(smoke / "heldout_p4.parquet").num_rows == 3 * 2
    assert [e["step"] for e in read_rows(smoke / "w0-1" / "lr_0.01" / "evals.jsonl")] == [2]
    out = capsys.readouterr().out
    assert "tokens/s" in out and "the full grid (2 LRs, window 0-3)" in out and "NO_DECISION" in out
    pushes = [args for name, args in p.calls if name == "hub_sync.py" and args[0] in ("push", "check")]
    assert not pushes and any(args[0] == "pull" for name, args in p.calls if name == "hub_sync.py")
    assert not (p.hub.root / "critic").exists()
