"""The sideways critic on CPU: a tiny Qwen3 + PEFT ValueModel, conftest's fake vLLM engine and grader, and a local
directory standing in for the Hub (hub_sync.py's own code runs against it). No GPU, no network."""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import json
import logging
import math
import os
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

from conftest import DIRTY, FakeEngine, FakeGradingPool, install_fake_vllm, load_script, make_tiny_qwen3  # noqa: E402
from critic_handoff import (  # noqa: E402
    checkpoint,
    data,
    grading,
    losses,
    prompts,
    rollout,
    runmeta,
    scoring,
    stats,
    train_critic,
    train_opsd,
)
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


def test_td_advantages_are_the_sum_of_the_remaining_td_deltas():
    v, R = np.array([0.2, 0.5, 0.4]), 1.0
    d, A = stats.td_deltas(v, R), stats.td_advantages(v, R)
    np.testing.assert_allclose(d, [0.3, -0.1, 0.6])
    np.testing.assert_allclose(A, [0.8, 0.5, 0.6])
    assert A[-1] == d[-1] == R - v[-1]  # the terminal step: both are R - V(s_{T-1})
    assert stats.td_advantages([0.3], 0.0).tolist() == stats.td_deltas([0.3], 0.0).tolist() == [-0.3]
    rng = np.random.default_rng(1)
    for T in (1, 2, 9, 64):
        v, R = rng.normal(size=T), float(rng.integers(0, 2))
        np.testing.assert_allclose(stats.td_advantages(v, R), np.cumsum(stats.td_deltas(v, R)[::-1])[::-1],
                                   atol=1e-12)  # A_t = sum of delta_j for j = t..T-1


def test_both_credit_agreement_views_by_hand_per_source_and_for_constant_inputs():
    on = train_critic.ONLINE
    v = np.array([0.2, 0.5, 0.4])  # R = 1: delta = [0.3, -0.1, 0.6], A = [0.8, 0.5, 0.6]
    item = {"prompt_id": "p", "reward": 1, "r": np.array([1.0, 2.0, 3.0]), "source": "math"}
    h = train_critic.credit_agreement([item], [v])
    assert h["td_spearman_seq_mean"] == pytest.approx(0.5)  # ranks of delta 2, 1, 3: rho = 1 - 6 * 2 / 24
    assert h["adv_spearman_seq_mean"] == pytest.approx(-0.5)  # ranks of A 3, 1, 2: rho = 1 - 6 * 6 / 24
    assert (h["td_spearman_pooled"], h["adv_spearman_pooled"], h["td_n_seq"], h["adv_n_seq"]) == (
        pytest.approx(0.5), pytest.approx(-0.5), 1, 1)
    # constant inputs give None: a flat r, or a flat V (A = R - V is then flat; delta is not)
    flat_r = train_critic.credit_agreement([{**item, "r": np.full(3, 0.7)}], [v])
    assert (flat_r["td_spearman_seq_mean"], flat_r["adv_spearman_seq_mean"], flat_r["td_n_seq"]) == (None, None, 0)
    flat_v = train_critic.credit_agreement([item], [np.full(3, 0.4)])
    assert flat_v["adv_spearman_seq_mean"] is None and flat_v["adv_n_seq"] == 0 and flat_v["td_n_seq"] == 1

    # online_metrics: every key prefixed, both views over all rollouts and per source
    items = make_items(n_prompts=6, rollouts=2, seed=7)
    for i, it in enumerate(items):
        it["source"] = "math" if i % 4 < 2 else "gsm8k"
    rng = np.random.default_rng(3)
    values = [rng.uniform(0, 1, size=len(it["completion_token_ids"])) for it in items]
    m = train_critic.online_metrics(items, values)
    assert all(key.startswith(on) for key in m)
    overall = train_critic.credit_agreement(items, values)
    assert {k: m[on + k] for k in overall} == overall
    by_source = m[on + "h5_by_source"]
    assert set(by_source) == {"gsm8k", "math"}
    for source, got in by_source.items():
        idx = [i for i, it in enumerate(items) if it["source"] == source]
        assert got == train_critic.credit_agreement([items[i] for i in idx], [values[i] for i in idx])
    assert by_source["math"]["td_spearman_pooled"] != overall["td_spearman_pooled"]


def test_bootstrap_cis_known_cases_and_degenerate_resamples():
    p = np.arange(9) / 8
    ev = stats.bootstrap_ci(stats.explained_variance_rows, (p, p + 0.5), 2000, 0)  # V = p + 0.5: EV 1 in every
    mse = stats.bootstrap_ci(stats.mse_rows, (p, p + 0.5), 2000, 0)  # replicate, and MSE exactly 0.25
    assert (ev["low"], ev["high"], mse["low"], mse["high"]) == (pytest.approx(1.0), pytest.approx(1.0), 0.25, 0.25)
    assert (mse["replicates"], mse["seed"], mse["percentiles"], mse["n_degenerate"]) == (2000, 0, [2.5, 97.5], 0)

    # a known CI: the MSE is a mean of squared errors, so its bootstrap CI ~ mean +- 1.96 sd / sqrt(n)
    rng = np.random.default_rng(5)
    t = rng.integers(0, 9, size=400) / 8
    err = rng.normal(0, 0.2, size=400)
    ci = stats.bootstrap_ci(stats.mse_rows, (t, t + err), 10000, 0)
    half = 1.96 * (err**2).std() / math.sqrt(400)
    assert ci["low"] == pytest.approx((err**2).mean() - half, abs=0.1 * half)
    assert ci["high"] == pytest.approx((err**2).mean() + half, abs=0.1 * half)
    assert stats.bootstrap_ci(stats.mse_rows, (t, t + err), 10000, 0) == ci  # the seed fixes it
    assert stats.bootstrap_ci(stats.mse_rows, (t, t + err), 10000, 1)["low"] != ci["low"]

    # degenerate resamples: with 2 prompts, a replicate that drew one prompt twice has a constant p_hat
    p2, v2 = np.array([0.0, 1.0]), np.array([0.1, 0.8])
    deg = stats.bootstrap_ci(stats.explained_variance_rows, (p2, v2), 1000, 3)
    idx = np.random.default_rng(3).integers(0, 2, size=(1000, 2))  # the same draws
    assert deg["n_degenerate"] == int((idx[:, 0] == idx[:, 1]).sum()) and 400 < deg["n_degenerate"] < 600
    assert deg["low"] == deg["high"] == pytest.approx(stats.explained_variance(p2, v2))  # = 0.91: both prompts
    flat = stats.bootstrap_ci(stats.explained_variance_rows, ([0.5] * 3, [0.4, 0.5, 0.6]), 100, 0)
    assert (flat["low"], flat["high"], flat["n_degenerate"]) == (None, None, 100)  # every replicate dropped


def test_rollout_macro_mse_weighs_every_rollout_the_same():
    rewards = [1, 0, 1]
    values = [np.zeros(1), np.zeros(9), np.zeros(0)]  # a short rollout far off, a long one exact, an empty one
    assert stats.rollout_mse_macro(rewards, values) == {"mse": 0.5, "n_rollouts": 2, "n_empty": 1}
    R = np.concatenate([np.full(len(v), float(r)) for r, v in zip(rewards, values)])
    assert stats.mse(R, np.concatenate(values)) == pytest.approx(0.1)  # token-weighted: the long rollout dominates
    assert stats.rollout_mse_macro([1], [np.zeros(0)]) == {"mse": None, "n_rollouts": 0, "n_empty": 1}


def test_report_only_v0_metrics_on_synthetic_data():
    p = np.array([0.1, 0.4, 0.6, 0.9, 0.3, 0.7])
    sources = ["gsm8k", "math", "math", "gsm8k", "math", "math"]
    levels = [None, 3, 5, None, 5, 4]
    rep = train_critic.v0_report(p, p + 0.5, sources, levels)  # V = p + 0.5: EV 1, bias 0.5, slope 1
    assert stats.explained_variance(p, p + 0.5) == pytest.approx(1.0)
    assert rep["bias"] == pytest.approx(0.5) and rep["mae"] == pytest.approx(0.5)
    assert rep["ols_slope"] == pytest.approx(1.0) and rep["ols_intercept"] == pytest.approx(-0.5)
    assert rep["by_source"]["gsm8k"] == {"n_prompts": 2, "ev": pytest.approx(1.0), "mse": pytest.approx(0.25)}
    assert rep["by_source"]["math"]["n_prompts"] == 4 and set(rep["by_level"]) == {"3", "4", "5"}
    assert rep["by_level"]["5"] == {"n_prompts": 2, "ev": pytest.approx(1.0), "mse": pytest.approx(0.25)}
    assert rep["by_level"]["3"]["ev"] is None  # one prompt: EV undefined
    slope, intercept = stats.ols([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])
    assert (slope, intercept) == (pytest.approx(2.0), pytest.approx(1.0))
    fresh = train_critic.v0_report(p, np.full(6, 0.483), sources, levels)  # a constant V(s_0): no OLS line
    assert (fresh["ols_slope"], fresh["ols_intercept"]) == (None, None)
    assert fresh["bias"] == pytest.approx(0.483 - p.mean())

    tok = train_critic.token_errors_by_reward([0, 0, 1, 1, 1], [0.2, 0.4, 0.5, 1.0, 0.8])
    assert tok["R=0"] == {"n_tokens": 2, "mse": pytest.approx(0.1), "mae": pytest.approx(0.3)}
    assert tok["R=1"] == {"n_tokens": 3, "mse": pytest.approx(0.29 / 3), "mae": pytest.approx(0.7 / 3)}
    assert train_critic.token_errors_by_reward([0, 0], [0.1, 0.2])["R=1"] == {"n_tokens": 0, "mse": None,
                                                                               "mae": None}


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
    assert {it["source"] for it in items} == {"gsm8k", "math"}


def test_a_window_with_a_prompt_in_two_rollout_steps_is_refused(tmp_path, phase_a_cfg):
    trunk = write_trunk(tmp_path / "phaseA" / "van-s0", phase_a_cfg, steps=range(2))
    assert sorted(train_critic.load_window(trunk, (0, 1))) == [0, 1]
    path = trunk / "rollouts" / "step_0001.parquet"
    rows = pq.read_table(path).to_pylist()
    for row in rows:  # step 0's gsm8k-train-2 again in step 1, in place of gsm8k-train-102
        if row["prompt_id"] == "gsm8k-train-102":
            row["prompt_id"] = "gsm8k-train-2"
    train_opsd._write_parquet(rows, train_opsd.rollout_schema(), path)
    with pytest.raises(ValueError, match=r"gsm8k-train-2 \(steps \[0, 1\]\).*prompt-disjoint"):
        train_critic.load_window(trunk, (0, 1))
    assert sorted(train_critic.load_window(trunk, (1, 1))) == [1]  # within one step it is whole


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
    on = train_critic.ONLINE
    assert m[on + "token_ev"] is not None and m[on + "ev_v0"] is not None and m[on + "token_mse"] > 0
    assert m[on + "td_n_seq"] > 0 and -1 <= m[on + "td_spearman_pooled"] <= 1
    assert m[on + "adv_n_seq"] > 0 and -1 <= m[on + "adv_spearman_pooled"] <= 1
    assert not {"loss", "ev_token", "ev_v0", "h5_spearman_pooled"} & set(m)  # every online metric is prefixed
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
    on = train_critic.ONLINE
    assert m[on + "token_ev"] is not None and m[on + "ev_v0"] is not None and m[on + "token_mse"] > 0
    for view in ("td", "adv"):
        assert (m[f"{on}{view}_spearman_pooled"], m[f"{on}{view}_spearman_seq_mean"], m[f"{on}{view}_n_seq"]) == (
            None, None, 0)
    assert m[on + "h5_by_source"] == {}  # fresh rollouts built without a source column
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
    """A fake Phase A trunk with the real rollout schema: rollouts/, adapters/step_000K, metrics.jsonl, run_meta.
    Odd prompts are MATH ones; ``leak_id`` replaces the first step's first prompt."""
    from safetensors.torch import save_file

    rng = random.Random(0)
    for s in steps:
        rows = []
        for p in range(n_prompts):
            math = p % 2 == 1
            pid = (leak_id if (leak_id and p == 0 and s == min(steps)) else
                   f"math-train-algebra-{100 * s + p}" if math else f"gsm8k-train-{100 * s + p}")
            prompt = [rng.randint(5, 250) for _ in range(rng.randint(3, 12))]
            for j in range(4):
                n = rng.randint(1, 15)
                rows.append({
                    "arm": "van", "seed": 0, "step": s, "prompt_id": pid, "sample_idx": j,
                    "source": "math" if math else "gsm8k", "level": 3 + p % 3 if math else None, "rollout_seed": 1,
                    "student_prompt_ids": prompt,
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
def pipeline(tmp_path, monkeypatch, phase_a_cfg, git_checkout):
    """A tiny critic config on disk, a fake trunk that exists only on a local 'Hub', in-process stand-ins for vLLM,
    grading, the train pool, the model and every subprocess (hub_sync.py and the held-out child), and a clean git
    checkout under test (git_checkout) in place of this one."""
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
                           git=git_checkout,
                           args=["--config", str(config), "--run", "van-s0", "--hf_repo", "me/runs", "--allow_dirty"])


def _tensors(ckpt: Path) -> dict:
    from safetensors.torch import load_file

    return {**load_file(str(ckpt / "adapter_model.safetensors")),
            **{f"head.{k}": v for k, v in load_file(str(ckpt / "value_head.safetensors")).items()}}


def _children(p) -> int:
    return sum(name == "train_critic.py" for name, _ in p.calls)


RECORD = ("selection.json", "critic_eval.json", "critic_eval_prompts.parquet")  # a window's record of its critic


def _record(win: Path) -> dict:
    """mtime (ns) and sha256 of each of the window's record files."""
    return {name: ((win / name).stat().st_mtime_ns, train_critic.file_sha256(win / name)) for name in RECORD}


def _age(win: Path) -> None:
    """Date the record files back to 2001, so that any rewrite, even of the same bytes, shows in their mtimes."""
    for name in RECORD:
        os.utime(win / name, ns=(10 ** 18, 10 ** 18))


def _pushes(p) -> list:
    return [args for name, args in p.calls if name == "hub_sync.py" and args[0] == "push"]


def _forget_final_evaluation(p, out_root: str = "critic") -> None:
    """Every LR done, the final evaluation never written: no critic_eval.json here or on the Hub. Such a rerun
    reuses the LRs (Replay.check_manifest) where a finished critic is only reported (train_critic.recorded_critic)."""
    for root in (p.runs, p.hub.root):
        (root / out_root / "van-s0" / "w0-3" / "critic_eval.json").unlink(missing_ok=True)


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
    assert json.loads((remote / "w0-3" / "lr_0.01" / "manifest.json").read_text())["identity"]["lr"] == 0.01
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
        on = train_critic.ONLINE
        for key in (on + "token_mse", on + "token_ev", on + "ev_v0", on + "td_spearman_pooled",
                    on + "adv_spearman_pooled", on + "h5_by_source", "grad_norm_preclip", "lr"):
            assert [r[key] for r in rows_a] == [r[key] for r in rows_b], (lr, key)

    # outputs
    selection = json.loads((win / "selection.json").read_text())
    report = json.loads((win / "critic_eval.json").read_text())
    selected = train_critic.lr_name(selection["selected_lr"])
    other = ({"lr_0.01", "lr_0.03"} - {selected}).pop()
    assert report["selected_lr"] == selection["selected_lr"] and set(report["lrs_final"]) == {"lr_0.01", "lr_0.03"}
    assert report["n_prompts"] == 6 and report["n_samples"] == 4 and report["n_rollouts"] == 24
    for key in ("EV_heldout", "noise_ceiling", "ev_over_ceiling", "ev_vs_base_p_hat", "token_ev_vs_R",
                "heldout_v0_bias_pK", "heldout_v0_mae_pK", "heldout_v0_ols_slope_pK", "heldout_v0_ols_intercept_pK"):
        assert key in report
    assert set(report["heldout_v0_by_source_pK"]) == {"gsm8k"} and report["heldout_v0_by_level_pK"] == {}
    assert set(report["heldout_token_by_reward"]) == {"R=0", "R=1"}
    last_eval = read_rows(win / "lr_0.01" / "evals.jsonl")[-1]
    assert {"val_token_by_reward", "heldout_v0_bias_pK", "heldout_v0_by_source_pK", "val_rollout_mse_macro",
            "val_n_rollouts_empty"} <= set(last_eval)
    # report-only diagnostics: bootstrap CIs, macro MSE, and per-prompt rows that reproduce the numbers offline
    for key in ("EV_heldout_bootstrap", "mse_vs_p_hat_k_bootstrap"):
        assert (report[key]["replicates"], report[key]["seed"], report[key]["percentiles"]) == (10000, 0, [2.5, 97.5])
    mse_ci = report["mse_vs_p_hat_k_bootstrap"]
    assert mse_ci["low"] <= report["mse_vs_p_hat_k"] <= mse_ci["high"] and mse_ci["n_degenerate"] == 0
    assert report["heldout_rollout_mse_macro"] > 0 and report["heldout_n_rollouts_empty"] == 0
    rows = pq.read_table(win / "critic_eval_prompts.parquet").to_pylist()
    assert [r["prompt_id"] for r in rows] == HELDOUT_IDS
    assert set(rows[0]) == {"prompt_id", "source", "level", "p_hat_k", "p_hat_base", "v0"}
    p_k, v0 = np.array([r["p_hat_k"] for r in rows]), np.array([r["v0"] for r in rows])
    assert stats.explained_variance(p_k, v0) == pytest.approx(report["EV_heldout"])
    assert stats.mse(p_k, v0) == pytest.approx(report["mse_vs_p_hat_k"])
    assert [r["p_hat_base"] for r in rows] == [0.125 * (i + 1) for i in range(6)]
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
    assert (rw / "critic_eval_prompts.parquet").is_file()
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


# ----------------------------------------------------------------- a finished critic is never evaluated again


def _never(monkeypatch, *names: str) -> None:
    for name in names:
        monkeypatch.setattr(train_critic, name, lambda *args, _name=name, **kwargs: pytest.fail(f"{_name} ran"))


def test_a_finished_critic_is_reported_and_nothing_is_evaluated_written_or_pushed(pipeline, monkeypatch, caplog):
    p = pipeline
    write_trunk(p.hub.root / "phaseA" / "van-s0", p.cfg, steps=range(4))
    assert train_critic.main(p.args) == 0
    win = p.runs / "critic" / "van-s0" / "w0-3"
    report = json.loads((win / "critic_eval.json").read_text(encoding="utf-8"))
    selection = json.loads((win / "selection.json").read_text(encoding="utf-8"))
    _age(win)
    before, meta = _record(win), {n: (win / n).read_bytes() for n in ("run_meta.json", "timing.json")}
    pushes, children = len(_pushes(p)), _children(p)
    _never(monkeypatch, "final_evaluation", "train_on_items", "push_final", "_child_heldout")
    caplog.set_level(logging.INFO, logger="critic")
    caplog.clear()
    assert train_critic.main(p.args) == 0
    assert _record(win) == before  # the three files: the same mtimes and sha256
    assert {n: (win / n).read_bytes() for n in ("run_meta.json", "timing.json")} == meta
    assert len(_pushes(p)) == pushes and _children(p) == children  # no push, no held-out generation
    selected, decision = train_critic.lr_name(selection["selected_lr"]), report["decision"]
    assert "K=4 is finished (every LR of the plan done" in caplog.text
    assert "nothing is evaluated, written or pushed" in caplog.text
    assert f"recorded selection: {selected} (final validation MSE " in caplog.text
    assert (f"recorded decision: {decision['decision']}, EV_heldout {train_critic._fmt(report['EV_heldout'])} "
            f"(gate {decision['gate_ev']}): {decision['message']}") in caplog.text
    assert "already done" not in caplog.text  # no LR was reused, so none was checked against its manifest


def test_a_finished_critics_record_only_on_the_hub_is_pulled_and_nothing_is_written(pipeline, monkeypatch, caplog):
    p = pipeline
    write_trunk(p.hub.root / "phaseA" / "van-s0", p.cfg, steps=range(4))
    assert train_critic.main(p.args) == 0
    win, remote = p.runs / "critic" / "van-s0" / "w0-3", p.hub.root / "critic" / "van-s0" / "w0-3"
    on_hub = {name: train_critic.file_sha256(remote / name) for name in RECORD}
    assert on_hub == {name: sha for name, (_, sha) in _record(win).items()}  # the run pushed its record
    _age(win)
    before, pushes = _record(win), len(_pushes(p))
    _never(monkeypatch, "final_evaluation", "train_on_items", "push_final", "_child_heldout")
    caplog.set_level(logging.INFO, logger="critic")

    (win / "critic_eval.json").unlink()  # critic_eval.json only on the Hub: pulled, the other two untouched
    caplog.clear()
    assert train_critic.main(p.args) == 0 and "nothing is evaluated, written or pushed" in caplog.text
    assert train_critic.file_sha256(win / "critic_eval.json") == on_hub["critic_eval.json"]
    assert {n: v for n, v in _record(win).items() if n != "critic_eval.json"} == {
        n: v for n, v in before.items() if n != "critic_eval.json"}
    assert len(_pushes(p)) == pushes

    shutil.rmtree(p.runs)  # another machine (the MI300X): the critic exists on the Hub only
    caplog.clear()
    assert train_critic.main(p.args) == 0 and "nothing is evaluated, written or pushed" in caplog.text
    assert {name: train_critic.file_sha256(win / name) for name in RECORD} == on_hub  # the record, as pulled
    assert {name: train_critic.file_sha256(remote / name) for name in RECORD} == on_hub  # the Hub's, untouched
    assert len(_pushes(p)) == pushes
    assert not (win / "run_meta.json").exists() and not (win / "timing.json").exists()  # nothing written
    assert not (p.runs / "phaseA").exists()  # a finished critic needs nothing from the trunk: nothing pulled


def test_lrs_done_without_a_final_evaluation_still_run_it(pipeline, monkeypatch, caplog):
    p = pipeline
    write_trunk(p.hub.root / "phaseA" / "van-s0", p.cfg, steps=range(4))
    assert train_critic.main(p.args) == 0
    win, remote = p.runs / "critic" / "van-s0" / "w0-3", p.hub.root / "critic" / "van-s0" / "w0-3"
    first = json.loads((win / "critic_eval.json").read_text(encoding="utf-8"))
    _age(win)
    pushes, real, evaluated = len(_pushes(p)), train_critic.final_evaluation, []

    def final_evaluation(*args, **kwargs):
        evaluated.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(train_critic, "final_evaluation", final_evaluation)
    _never(monkeypatch, "train_on_items")
    _forget_final_evaluation(p)
    caplog.set_level(logging.INFO, logger="critic")
    caplog.clear()
    assert train_critic.main(p.args) == 0
    assert evaluated == [1] and "already done" in caplog.text and "is finished" not in caplog.text  # LRs reused
    again = json.loads((win / "critic_eval.json").read_text(encoding="utf-8"))
    assert again["selected_lr"] == first["selected_lr"] and again["decision"] == first["decision"]
    for key in ("mse_vs_p_hat_k", "ev_vs_base_p_hat"):  # the same critic, evaluated again
        assert again[key] == pytest.approx(first[key]), key
    assert all(mtime > 10 ** 18 for mtime, _ in _record(win).values())  # all three written again, as before
    assert len(_pushes(p)) == pushes + 1 and (remote / "critic_eval.json").is_file()  # and pushed


# ------------------------------------------------------------------------------ manifests: what made what


def _disconnect_at_rollout_step_2(monkeypatch):
    real, count = train_critic.train_on_items, {"n": 0}

    def train_on_items(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 3:  # first LR, rollout step 2: right after the step-2 checkpoint and resume state
            raise RuntimeError("simulated disconnect")
        return real(*args, **kwargs)

    monkeypatch.setattr(train_critic, "train_on_items", train_on_items)
    return real


def test_a_later_commit_changing_listed_critic_code_blocks_resuming(pipeline, monkeypatch, caplog):
    names = {Path(p).name for p in train_critic.CRITIC_CODE}
    assert {"train_opsd.py", "checkpoint.py", "config.py"} <= names  # warmup_factor and lora_config, resume, seeds
    assert not names & {"rollout.py", "grading.py", "prompts.py", "data.py"}  # held-out generation only
    p = pipeline
    source = resolve_path("src/critic_handoff/train_opsd.py").read_text(encoding="utf-8")
    p.git.write("src/critic_handoff/train_opsd.py", source)
    p.git.write("src/critic_handoff/rollout.py", "# held-out generation only\n")
    recorded = p.git.commit("the code the critic starts from")
    write_trunk(p.hub.root / "phaseA" / "van-s0", p.cfg, steps=range(4))
    real = _disconnect_at_rollout_step_2(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated disconnect"):
        train_critic.main(p.args)
    monkeypatch.setattr(train_critic, "train_on_items", real)
    lr_dir = p.runs / "critic" / "van-s0" / "w0-3" / "lr_0.01"
    assert json.loads((lr_dir / "manifest.json").read_text(encoding="utf-8"))["code"]["commit"] == recorded

    changed = source.replace("(epoch + 1) / warmup", "epoch / warmup")  # warmup_factor
    assert changed != source
    p.git.write("src/critic_handoff/train_opsd.py", changed)
    p.git.commit("change warmup_factor")
    caplog.clear()
    assert train_critic.main(p.args) == 2  # the resume is refused, naming the file
    assert "the critic code changed since" in caplog.text and "src/critic_handoff/train_opsd.py" in caplog.text
    assert checkpoint.read_state_meta(lr_dir / "resume")["next_step"] == 2  # untouched

    p.git.git("checkout", "-q", recorded)  # the recorded commit (what the README says to do): it resumes
    assert train_critic.main(p.args) == 0
    assert [r["rollout_step"] for r in read_rows(lr_dir / "metrics.jsonl")] == [0, 1, 2, 3]
    p.git.write("src/critic_handoff/rollout.py", "# changed\n")  # a later commit outside CRITIC_CODE
    p.git.commit("change rollout.py")
    _forget_final_evaluation(p)  # so that the LRs are reused (a finished critic is only reported)
    caplog.clear()
    assert train_critic.main(p.args) == 0 and "changes none of critic.py" in caplog.text  # reused, logged


def test_dirty_trees_never_reuse_or_resume_a_critic_lr(pipeline, caplog):
    p = pipeline
    write_trunk(p.hub.root / "phaseA" / "van-s0", p.cfg, steps=range(4))
    assert train_critic.main(p.args) == 0
    _forget_final_evaluation(p)  # so that the reruns reuse the LRs (a finished critic is only reported)
    for how in DIRTY:  # a clean-started LR directory is not reused from a dirty tree (even with --allow_dirty)
        p.git.make_dirty(how)
        caplog.clear()
        assert train_critic.main(p.args) == 2, how
        assert "the git tree has uncommitted changes" in caplog.text, how
        p.git.clean()
    assert train_critic.main(p.args) == 0  # clean again: reused

    # a fresh start from a dirty tree runs (--allow_dirty) and says so; its LR directories are never reused
    p.git.make_dirty("staged")
    dirty_run = [*p.args, f"critic.out_root={(p.runs / 'dirty').as_posix()}"]
    assert train_critic.main(dirty_run) == 0
    lr_dir = p.runs / "dirty" / "van-s0" / "w0-3" / "lr_0.01"
    assert json.loads((lr_dir / "manifest.json").read_text(encoding="utf-8"))["code"]["dirty"] is True
    p.git.clean()
    _forget_final_evaluation(p, "dirty")
    caplog.clear()
    assert train_critic.main(dirty_run) == 2
    assert f"{lr_dir} started with uncommitted changes; delete {lr_dir} to redo" in caplog.text


def test_heldout_row_checks_find_duplicate_missing_and_foreign_samples():
    ids = ["a", "b"]
    rows = [{"prompt_id": pid, "sample_idx": j, "adapter_id": "sha"} for pid in ids for j in range(3)]

    def check(rs):
        return train_critic.heldout_row_problems(rs, ids, 3, {"a", "b", "c"}, "sha")

    assert check(rows) == []
    assert check(rows[:-1]) == ["1 prompts without exactly sample_idx 0..2: b (duplicated [], missing [2], "
                                "out of range [])"]
    assert "a (duplicated [1], missing [], out of range [])" in check([*rows, dict(rows[1])])[0]
    assert "out of range [3]" in check([*rows, {"prompt_id": "a", "sample_idx": 3, "adapter_id": "sha"}])[0]
    assert check([*rows, {"prompt_id": "c", "sample_idx": 0, "adapter_id": "sha"}]) == [
        "1 prompts this run does not use: ['c']"]
    assert check([*rows, {"prompt_id": "z", "sample_idx": 0, "adapter_id": "sha"}]) == [
        "1 prompts that are not critic_heldout prompts: ['z']"]
    assert check(rows[:3]) == ["1 prompts missing: ['b']"]
    assert "adapters ['old', 'sha']" in check([{**rows[0], "adapter_id": "old"}, *rows[1:]])[0]


def test_heldout_targets_are_reused_only_with_the_same_manifest_and_whole_rows(pipeline, monkeypatch, caplog):
    from safetensors.torch import save_file

    p = pipeline
    write_trunk(p.runs / "phaseA" / "van-s0", p.cfg, steps=range(4))
    plan = train_critic.make_plan(p.cfg, "van-s0")
    trunk = train_critic.trunk_identity(plan.trunk_dir, "van-s0")
    records = train_critic.heldout_records(p.cfg)

    def ready(cfg=p.cfg) -> bool:
        caplog.clear()
        return train_critic.heldout_ready(cfg, plan, trunk, records)

    assert not ready()
    train_critic.generate_heldout(p.cfg, plan, trunk, records)
    assert ready()  # the same setup reuses the file
    manifest = json.loads(plan.heldout_path.with_suffix(".json").read_text(encoding="utf-8"))["manifest"]
    assert manifest["sampling"] == {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 2048, "enable_thinking": False}
    assert (manifest["seed_inputs"], manifest["n_prompts"], manifest["n_samples"]) == ({"trunk_seed": 0, "k": 4}, 6, 4)
    assert manifest["grading_timeout_s"] == 10 and manifest["model"]["revision"] == p.cfg["model"]["revision"]
    assert manifest["heldout_revisions"] == revisions(p.cfg) and manifest["prompt_version"] == prompts.PROMPT_VERSION

    hot = copy.deepcopy(p.cfg)
    hot["sampling"]["temperature"] = 0.7
    assert not ready(hot) and "sampling.temperature: saved 1.0, now 0.7" in caplog.text
    with monkeypatch.context() as m:
        m.setattr(grading, "grader_id", lambda info=None: "math_verify|math-verify==9.9")
        assert not ready() and "grader_id: saved" in caplog.text
    with monkeypatch.context() as m:
        m.setattr(prompts, "PROMPT_VERSION", "v2")
        assert not ready() and "prompt_version: saved 'v1', now 'v2'" in caplog.text
    weights = plan.adapter_dir / "adapter_model.safetensors"
    original = weights.read_bytes()
    save_file({"w": torch.arange(4.0)}, str(weights))  # another fork adapter
    assert not ready() and "adapter_sha256: saved" in caplog.text
    weights.write_bytes(original)
    assert ready()

    rows = pq.read_table(plan.heldout_path).to_pylist()
    rows[1]["sample_idx"] = 0  # the first prompt: sample 0 twice, sample 1 missing
    train_opsd._write_parquet(rows, train_critic.heldout_schema(), plan.heldout_path)
    assert not ready() and f"{records[0]['id']} (duplicated [0], missing [1]" in caplog.text


def test_lr_dirs_are_reused_or_resumed_only_with_the_same_manifest(pipeline, monkeypatch, caplog):
    p = pipeline
    write_trunk(p.hub.root / "phaseA" / "van-s0", p.cfg, steps=range(4))
    assert train_critic.main(p.args) == 0
    win = p.runs / "critic" / "van-s0" / "w0-3"
    path = win / "lr_0.01" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    ident = manifest["identity"]
    assert (ident["run"], ident["window"], ident["k"], ident["lr"]) == ("van-s0", [0, 3], 4, 0.01)
    assert ident["trunk"] == {"arm": "van", "seed": 0, "git_commit": None, "phaseA_config_hash": None}
    assert ident["config_hash"] == train_critic.config_hash(p.cfg) and ident["n_val_prompts"] == 4 * 3
    assert manifest["code"]["commit"] == runmeta.git_info()["commit"]
    assert (p.hub.root / "critic" / "van-s0" / "w0-3" / "lr_0.01" / "manifest.json").is_file()

    # the same config again: both LRs are reused; nothing is retrained or regenerated. Each rerun below first drops
    # the final evaluation, so that it reuses the LRs (a finished critic is only reported)
    monkeypatch.setattr(train_critic, "train_on_items", lambda *args, **kwargs: pytest.fail("an LR was retrained"))
    children = _children(p)
    _forget_final_evaluation(p)
    assert train_critic.main(p.args) == 0 and _children(p) == children

    def refusal(*overrides: str) -> str:
        _forget_final_evaluation(p)
        caplog.clear()
        assert train_critic.main([*p.args, *overrides]) == 2
        return caplog.text

    assert "config.critic.warmup_steps: saved 2, now 3" in refusal("critic.warmup_steps=3")
    assert "config.critic.minibatches_per_step: saved 4, now 2" in refusal("critic.minibatches_per_step=2")
    step1 = p.runs / "phaseA" / "van-s0" / "rollouts" / "step_0001.parquet"
    original = step1.read_bytes()
    rows = pq.read_table(step1).to_pylist()
    rows[0]["reward"] = 1 - rows[0]["reward"]
    train_opsd._write_parquet(rows, train_opsd.rollout_schema(), step1)
    assert "train_data_sha256: saved" in refusal()
    step1.write_bytes(original)
    heldout = p.runs / "critic" / "van-s0" / "heldout_p4.parquet"
    original = heldout.read_bytes()
    rows = pq.read_table(heldout).to_pylist()
    rows[0]["reward"] = 1 - rows[0]["reward"]
    train_opsd._write_parquet(rows, train_critic.heldout_schema(), heldout)
    assert "heldout_sha256: saved" in refusal() and _children(p) == children  # it still passes heldout_ready
    heldout.write_bytes(original)
    for name, value in (("window", [0, 2]), ("k", 5)):  # both are in the manifest, though not in the LR's path
        replay = train_critic.Replay(cfg=p.cfg, plan=None, trunk={}, chash="", steps={}, heldout={}, hub=None,
                                     budget=None, identity={**{k: v for k, v in ident.items() if k != "lr"},
                                                            name: value})
        with pytest.raises(train_critic.ResumeError, match=f"{name}: saved"):
            replay.check_manifest(0.01, win / "lr_0.01")
    path.rename(path.with_name("manifest.bak"))
    assert "but no manifest.json" in refusal()
    path.with_name("manifest.bak").rename(path)

    # a later commit: reused, and recorded, if it changes none of CRITIC_CODE; refused if it does
    with monkeypatch.context() as m:
        m.setattr(runmeta, "git_info", lambda root=None: {"commit": "f" * 40, "dirty": False, "branch": "main"})
        m.setattr(runmeta, "git_changed_files", lambda base, paths, root=None: [])
        _forget_final_evaluation(p)
        caplog.clear()
        assert train_critic.main(p.args) == 0 and "changes none of critic.py" in caplog.text
        assert json.loads(path.read_text(encoding="utf-8"))["code"] == {**manifest["code"], "later_commits": ["f" * 40]}
        m.setattr(runmeta, "git_changed_files", lambda base, paths, root=None: ["src/critic_handoff/stats.py"])
        assert "the critic code changed since" in refusal() and "src/critic_handoff/stats.py" in caplog.text
        m.setattr(runmeta, "git_changed_files", lambda base, paths, root=None: None)
        assert "which git cannot compare" in refusal()


def test_an_lr_resume_in_another_environment_is_refused_unless_allowed_and_recorded(pipeline, monkeypatch, caplog):
    p = pipeline
    first = {"python": "3.12.4", "packages": {"torch": "2.14.0", "vllm": "0.33.0", "transformers": "5.20.2",
                                              "peft": "0.22.0", "eval-anything_commit": "abc", "math-verify": "0.9.0"},
             "platform": {"gpu_name": "NVIDIA A100-SXM4-40GB", "backend": "cuda"}}
    sessions = {"now": first}
    monkeypatch.setattr(runmeta, "session_env", lambda: copy.deepcopy(sessions["now"]))
    write_trunk(p.hub.root / "phaseA" / "van-s0", p.cfg, steps=range(4))
    real = _disconnect_at_rollout_step_2(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated disconnect"):
        train_critic.main(p.args)
    monkeypatch.setattr(train_critic, "train_on_items", real)
    lr_dir = p.runs / "critic" / "van-s0" / "w0-3" / "lr_0.01"

    def history():
        return json.loads((lr_dir / "manifest.json").read_text(encoding="utf-8"))["resume_history"]

    assert [(h["start_step"], h["env"]) for h in history()] == [(0, first)]  # the LR's first session
    sessions["now"] = {**first, "packages": {**first["packages"], "vllm": "0.34.0"}}
    caplog.clear()
    assert train_critic.main(p.args) == 2  # refused, naming the difference
    assert "vllm: 0.33.0 -> 0.34.0" in caplog.text and "--allow_env_change" in caplog.text
    assert checkpoint.read_state_meta(lr_dir / "resume")["next_step"] == 2  # untouched
    assert train_critic.main([*p.args, "--allow_env_change"]) == 0
    assert [r["rollout_step"] for r in read_rows(lr_dir / "metrics.jsonl")] == [0, 1, 2, 3]
    resumed = history()
    assert [h["start_step"] for h in resumed] == [0, 2] and resumed[0]["env"] == first  # the first record is kept
    assert resumed[1]["allow_env_change"] is True and resumed[1]["env_changes"] == ["vllm: 0.33.0 -> 0.34.0"]
