"""Shared test helpers. Every test runs on CPU without network; network-dependent tests skip themselves."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def load_script(name: str):
    """Import scripts/<name>.py as a module (scripts/ is not a package)."""
    module_name = f"_script_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def math_verify_available() -> bool:
    """math-verify needs Python >= 3.10; on older interpreters its import fails with TypeError, not ImportError."""
    try:
        import math_verify  # noqa: F401
    except Exception:
        return False
    return True


needs_math_verify = pytest.mark.skipif(
    not math_verify_available(), reason="math-verify is not importable (needs Python >= 3.10 and pip install -e .)"
)


@pytest.fixture
def cfg():
    from critic_handoff.config import load_config

    return load_config("configs/phase0.yaml")


@pytest.fixture
def phase_a_cfg():
    from critic_handoff.config import load_config

    return load_config("configs/phaseA.yaml")


class StubChatTokenizer:
    """Minimal Qwen3-like tokenizer: chat template with the thinking-off suffix, 1 char = 1 token id."""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        self.calls.append({"tokenize": tokenize, "add_generation_prompt": add_generation_prompt,
                           "enable_thinking": enable_thinking})
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
            if enable_thinking is False:
                text += "<think>\n\n</think>\n\n"
        return text

    def __call__(self, text, add_special_tokens=True):
        self.calls.append({"add_special_tokens": add_special_tokens})
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


@pytest.fixture
def stub_tokenizer():
    return StubChatTokenizer()


def make_tiny_qwen3(vocab_size: int = 101, max_position_embeddings: int = 256, seed: int = 0):
    """A NEW randomly initialised 2-layer Qwen3 (no download), fp32, SDPA attention, eval mode.

    The same arguments always give the same weights. Use a fresh one wherever PEFT wraps (mutates) the model.
    """
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=max_position_embeddings,
        tie_word_embeddings=False, pad_token_id=0, initializer_range=0.2,
    )
    model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    assert model.config._attn_implementation == "sdpa"
    return model.float().eval()


@pytest.fixture(scope="session")
def tiny_qwen3():
    """A randomly initialised 2-layer Qwen3 (no download), fp32, SDPA attention, eval mode. Shared: never wrap it."""
    pytest.importorskip("torch")
    return make_tiny_qwen3()
