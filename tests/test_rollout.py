"""rollout.py against a fake vllm module (vLLM itself is never imported in tests)."""

from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace

import pytest

from critic_handoff import rollout


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeLoRARequest:
    def __init__(self, name, lora_int_id, path):
        self.name, self.lora_int_id, self.path = name, lora_int_id, path


class FakeLLM:
    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []
        FakeLLM.instances.append(self)

    def generate(self, inputs, sampling, **kwargs):
        self.calls.append((inputs, sampling, kwargs))
        outputs = []
        for i, _ in enumerate(inputs):
            sp = sampling[i] if isinstance(sampling, list) else sampling
            # returned out of order on purpose: generate() must sort samples by index
            completions = [
                SimpleNamespace(index=j, text=f"p{i}s{j}", token_ids=(i, j, 99)[: j + 1],
                                finish_reason="length" if j == 0 else "stop")
                for j in reversed(range(sp.n))
            ]
            outputs.append(SimpleNamespace(outputs=completions))
        return outputs


@pytest.fixture
def fake_vllm(monkeypatch):
    vllm = types.ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams = FakeLLM, FakeSamplingParams
    lora = types.ModuleType("vllm.lora")
    request = types.ModuleType("vllm.lora.request")
    request.LoRARequest = FakeLoRARequest
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", request)
    FakeLLM.instances.clear()
    return vllm


def test_make_llm_settings(cfg, fake_vllm):
    llm = rollout.make_llm(cfg)
    pinned = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    assert llm.kwargs == {
        "model": "Qwen/Qwen3-1.7B", "revision": pinned, "tokenizer_revision": pinned, "dtype": "bfloat16",
        "gpu_memory_utilization": 0.85, "max_model_len": 4096, "seed": 0, "enable_prefix_caching": True,
    }
    cfg["engine"]["extra_kwargs"] = {"max_num_seqs": 512}
    lora_llm = rollout.make_llm(cfg, enable_lora=True)
    assert lora_llm.kwargs["enable_lora"] is True
    assert lora_llm.kwargs["max_lora_rank"] == 64
    assert lora_llm.kwargs["max_num_seqs"] == 512


def test_generate_single_call_structure_and_seeds(fake_vllm):
    llm = FakeLLM()
    out = rollout.generate(llm, ["text prompt", [1, 2, 3]], 3, [11, 22], 16, temperature=1.0, top_p=1.0)
    assert len(llm.calls) == 1  # every prompt in ONE llm.generate call
    inputs, sampling, kwargs = llm.calls[0]
    assert inputs == ["text prompt", {"prompt_token_ids": [1, 2, 3]}]
    assert [sp.seed for sp in sampling] == [11, 22]
    assert all((sp.n, sp.temperature, sp.top_p, sp.max_tokens) == (3, 1.0, 1.0, 16) for sp in sampling)
    assert "lora_request" not in kwargs
    assert out == [
        [{"text": f"p{i}s{j}", "token_ids": list((i, j, 99)[: j + 1]), "finish_reason": "length" if j == 0 else "stop"}
         for j in range(3)]
        for i in range(2)
    ]
    assert out.stats["new_tokens"] == 2 * (1 + 2 + 3)
    assert out.stats["samples"] == 6


def test_generate_seed_forms(fake_vllm):
    llm = FakeLLM()
    rollout.generate(llm, ["a", "b"], 2, 7, 8, temperature=0.5, top_p=0.9)
    assert llm.calls[-1][1].seed == 7
    rollout.generate(llm, ["a"], 2, None, 8, temperature=0.5, top_p=0.9)
    assert llm.calls[-1][1].seed is None
    with pytest.raises(ValueError, match="seeds"):
        rollout.generate(llm, ["a", "b"], 2, [1], 8, temperature=0.5, top_p=0.9)


class LogprobLLM(FakeLLM):
    """Returns vLLM-style log-probs when SamplingParams asks for them: one {token_id: Logprob} per token."""

    def __init__(self, broken=False, **kwargs):
        super().__init__(**kwargs)
        self.broken = broken

    def generate(self, inputs, sampling, **kwargs):
        outputs = super().generate(inputs, sampling, **kwargs)
        for out in outputs:
            for c in out.outputs:
                c.logprobs = [{t: SimpleNamespace(logprob=-0.1 * (k + 1), rank=1)} for k, t in enumerate(c.token_ids)]
                if self.broken:
                    c.logprobs = c.logprobs[:-1]
        return outputs


def test_generate_can_return_the_samplers_log_probs(fake_vllm):
    llm = LogprobLLM()
    out = rollout.generate(llm, [[1, 2]], 3, [5], 16, temperature=1.0, top_p=1.0, return_logprobs=True)
    assert all(sp.logprobs == 0 for sp in llm.calls[-1][1])  # only the sampled token's log-prob
    assert [s["logprobs"] for s in out[0]] == [pytest.approx([-0.1 * (k + 1) for k in range(j + 1)]) for j in range(3)]
    plain = rollout.generate(llm, [[1, 2]], 3, [5], 16, temperature=1.0, top_p=1.0)
    assert not hasattr(llm.calls[-1][1][0], "logprobs") and "logprobs" not in plain[0][0]  # Phase 0 unchanged
    with pytest.raises(RuntimeError, match="log-prob entries"):
        rollout.generate(LogprobLLM(broken=True), [[1, 2]], 2, [5], 16, temperature=1.0, top_p=1.0,
                         return_logprobs=True)


def test_lora_request_is_stable_and_tracks_weights(fake_vllm, tmp_path):
    llm = FakeLLM()
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    with pytest.raises(FileNotFoundError):
        rollout.lora_request(adapter)
    (adapter / "adapter_model.safetensors").write_bytes(b"weights-v1")
    rollout.generate(llm, ["a"], 1, 0, 4, lora_path=adapter, temperature=1.0, top_p=1.0)
    first = llm.calls[-1][2]["lora_request"]
    assert first.path == os.path.abspath(adapter)
    assert rollout.lora_request(adapter).lora_int_id == first.lora_int_id
    (adapter / "adapter_model.safetensors").write_bytes(b"weights-v2")
    assert rollout.lora_request(adapter).lora_int_id != first.lora_int_id


def test_sample_takes_sampling_settings_from_config(cfg, fake_vllm):
    llm = FakeLLM()
    rollout.sample(llm, [[1, 2]], cfg, n=8, seed=[5])
    sp = llm.calls[-1][1][0]
    assert (sp.n, sp.temperature, sp.top_p, sp.max_tokens, sp.seed) == (
        8, 1.0, 1.0, cfg["sampling"]["max_new_tokens"], 5)
