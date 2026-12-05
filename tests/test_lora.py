"""The LoRA policy on a tiny Qwen3 with PEFT (CPU): B = 0 is the base model, one update leaves the teacher (adapter
off) untouched and moves only LoRA weights, padding invariance, and the checkpoint round trip."""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from conftest import make_tiny_qwen3  # noqa: E402
from critic_handoff import checkpoint, losses, scoring, train_opsd  # noqa: E402

PROMPTS = [[5, 6, 7], [8, 9, 10, 11, 12, 13], [14, 15]]
TEACHER_PROMPTS = [[40, 41, 42, 43] + p for p in PROMPTS]
COMPLETIONS = [[20, 21, 22, 23], [24], [25, 26, 27, 28, 29, 30]]


@pytest.fixture
def lora_cfg(phase_a_cfg, monkeypatch):
    phase_a_cfg["lora"].update(r=4, alpha=8)
    phase_a_cfg["train"]["lr"] = 1.0e-2
    monkeypatch.setattr(scoring, "load_model", lambda cfg, device: make_tiny_qwen3())
    return phase_a_cfg


def _logits(model, prompts, adapter=True):
    return train_opsd.policy_logits(model, prompts, COMPLETIONS, adapter=adapter, grad=False)[0]


def _lora(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def test_policy_has_fp32_lora_on_a_frozen_base_with_seeded_init(lora_cfg):
    model = train_opsd.build_policy(lora_cfg, "cpu")
    trainable = _lora(model)
    targets = set(lora_cfg["lora"]["target_modules"])
    assert trainable and all("lora_" in n for n in trainable)
    assert {n.split(".lora_")[0].rsplit(".", 1)[-1] for n in trainable} == targets
    assert all(p.dtype == torch.float32 for p in trainable.values())
    assert all(bool((p == 0).all()) for n, p in trainable.items() if "lora_B" in n)
    assert not any(p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    # the same train.seed draws the same A (whatever the arm); another seed draws another
    lora_cfg["train"]["arm"] = "sq"
    assert all(torch.equal(p, trainable[n]) for n, p in _lora(train_opsd.build_policy(lora_cfg, "cpu")).items())
    lora_cfg["train"]["seed"] = 1
    other = _lora(train_opsd.build_policy(lora_cfg, "cpu"))
    assert not all(torch.equal(p, trainable[n]) for n, p in other.items() if "lora_A" in n)


def test_zero_B_adapter_reproduces_the_base_model_exactly(lora_cfg):
    model = train_opsd.build_policy(lora_cfg, "cpu")
    with torch.no_grad():
        reference, _ = scoring.completion_logits(make_tiny_qwen3().eval(), PROMPTS, COMPLETIONS)
    on, off = _logits(model, PROMPTS, adapter=True), _logits(model, PROMPTS, adapter=False)
    assert torch.equal(on, off)
    # Adapter off is the base model; PEFT's wrapped forward rounds differently from a plain copy (~4e-7 here).
    torch.testing.assert_close(off, reference, atol=1e-6, rtol=1e-6)


def test_one_update_moves_only_lora_and_leaves_the_teacher_frozen(lora_cfg):
    model = train_opsd.build_policy(lora_cfg, "cpu")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer, _ = train_opsd.make_optimizer(lora_cfg, params)
    base_before = {k: v.clone() for k, v in model.get_base_model().state_dict().items() if "lora_" not in k}
    lora_before = _lora(model)
    teacher_before = _logits(model, TEACHER_PROMPTS, adapter=False)

    t_logits, mask = train_opsd.policy_logits(model, TEACHER_PROMPTS, COMPLETIONS, adapter=False, grad=False)
    s_logits, _ = train_opsd.policy_logits(model, PROMPTS, COMPLETIONS, adapter=True, grad=True)
    stats = losses.opsd_backward(s_logits, t_logits, mask, scoring.completion_targets(COMPLETIONS), "van", 2)
    assert all(p.grad is not None for p in params)  # gradient checkpointing (non-reentrant) reached every layer
    losses.finalize_grads(params, "van", stats.n_tokens, stats.sum_D)
    optimizer.step()

    assert torch.equal(_logits(model, TEACHER_PROMPTS, adapter=False), teacher_before)  # the teacher is frozen
    after = model.get_base_model().state_dict()
    assert all(torch.equal(after[k], v) for k, v in base_before.items())
    changed = [n for n, p in _lora(model).items() if not torch.equal(p, lora_before[n])]
    assert changed and all("lora_B" in n for n in changed)  # with B = 0, A's first gradient is exactly 0
    assert not torch.equal(_logits(model, PROMPTS, adapter=True), _logits(model, PROMPTS, adapter=False))


def test_padding_invariance_and_grad_mode_agree(lora_cfg):
    model = train_opsd.build_policy(lora_cfg, "cpu")
    rng = random.Random(0)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.tensor([rng.gauss(0, 0.2) for _ in range(p.numel())]).view_as(p))
    targets = scoring.completion_targets(COMPLETIONS)

    def logp(logits, tgt):
        return logits.detach().float().log_softmax(-1).gather(-1, tgt[..., None]).squeeze(-1)

    batched = logp(_logits(model, PROMPTS), targets)
    for i, (prompt, completion) in enumerate(zip(PROMPTS, COMPLETIONS)):
        single, _ = train_opsd.policy_logits(model, [prompt], [completion], adapter=True, grad=False)
        torch.testing.assert_close(batched[i, : len(completion)], logp(single, torch.tensor([completion]))[0],
                                   atol=1e-5, rtol=1e-4)
    with_grad, _ = train_opsd.policy_logits(model, PROMPTS, COMPLETIONS, adapter=True, grad=True)
    torch.testing.assert_close(logp(with_grad, targets), batched, atol=1e-6, rtol=1e-5)  # checkpointed forward


def test_training_state_round_trip(lora_cfg, tmp_path):
    model = train_opsd.build_policy(lora_cfg, "cpu")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer, scheduler = train_opsd.make_optimizer(lora_cfg, params)
    for p in params:
        p.grad = torch.full_like(p, 0.01)
    optimizer.step()
    scheduler.step()
    saved = _lora(model)
    checkpoint.save_state(tmp_path / "resume", model=model, optimizer=optimizer, scheduler=scheduler,
                          meta={"step": 1, "arm": "van"})
    expected_draw = torch.rand(3)  # the RNG stream right after the save

    fresh = train_opsd.build_policy(lora_cfg, "cpu")
    fresh_params = [p for p in fresh.parameters() if p.requires_grad]
    opt2, sched2 = train_opsd.make_optimizer(lora_cfg, fresh_params)
    meta = checkpoint.load_state(tmp_path / "resume", model=fresh, optimizer=opt2, scheduler=sched2)
    assert meta == {"step": 1, "arm": "van"}
    assert all(torch.equal(p, saved[n]) for n, p in _lora(fresh).items())
    assert torch.equal(torch.rand(3), expected_draw)
    assert sched2.last_epoch == scheduler.last_epoch and opt2.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    state, state2 = optimizer.state_dict()["state"], opt2.state_dict()["state"]
    assert all(torch.equal(state[k]["exp_avg"], state2[k]["exp_avg"]) for k in state)
    assert (tmp_path / "resume" / "adapter" / "adapter_model.safetensors").is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["resume"]  # no .tmp/.old left behind


def test_interrupted_directory_swap_is_repaired(tmp_path):
    final = tmp_path / "resume"
    (tmp_path / "resume.old").mkdir()
    (tmp_path / "resume.old" / "state.json").write_text('{"step": 10}', encoding="utf-8")
    (tmp_path / "resume.tmp").mkdir()  # the new version never finished
    assert checkpoint.read_state_meta(final) == {"step": 10}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["resume"]
    (final / "state.json").unlink()
    assert checkpoint.read_state_meta(final) is None  # incomplete: never loaded
