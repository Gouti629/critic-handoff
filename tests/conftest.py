"""Shared test helpers. Every test runs on CPU without network; network-dependent tests skip themselves."""

from __future__ import annotations

import importlib.util
import random
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
EOS = 3  # FakeEngine's end-of-sequence token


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


# ------------------------------------------------------------------------------- a git checkout under test


class GitCheckout:
    """A throwaway git repository that runmeta reads in place of this checkout (runmeta.repo_root is patched), so a
    test sets clean, dirty and committed states itself. Starts clean at one commit: README.md and the repo's
    .gitignore; no global excludes file."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True)
        self.git("init", "-q")
        for key, value in (("user.name", "test"), ("user.email", "test@example.com"),
                           ("core.excludesFile", str(root.parent / "no-global-excludes"))):
            self.git("config", key, value)
        shutil.copyfile(ROOT / ".gitignore", root / ".gitignore")
        self.write("README.md", "a checkout under test\n")
        self.commit("initial")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True,
                              check=True).stdout.strip()

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.head()

    def head(self) -> str:
        return self.git("rev-parse", "HEAD")

    def make_dirty(self, how: str) -> None:
        """'modified' (a tracked file edited), 'staged' (an edit in the index) or 'untracked' (a new file)."""
        if how == "untracked":
            self.write("notes.txt", "new\n")
            return
        self.write("README.md", f"{how}\n")
        if how == "staged":
            self.git("add", "README.md")
        elif how != "modified":
            raise ValueError(how)

    def clean(self) -> None:
        self.git("reset", "-q", "--hard")
        self.git("clean", "-q", "-fd")


DIRTY = ("modified", "staged", "untracked")


@pytest.fixture
def git_checkout(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    from critic_handoff import runmeta

    checkout = GitCheckout(tmp_path / "git_checkout")
    monkeypatch.setattr(runmeta, "repo_root", lambda: checkout.root)
    return checkout


# ------------------------------------------------------------------ vLLM and grading stand-ins (no GPU)


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeLoRARequest:
    def __init__(self, name, lora_int_id, path):
        self.name, self.lora_int_id, self.path = name, lora_int_id, path


class FakeEngine:
    """vLLM stand-in. Sample j of a prompt with seed s comes from Random(s + j), like vLLM's per-sample seeds:
    2-6 tokens then EOS, except sample 0, which is cut off (finish_reason "length", no EOS). It answers right when
    s + j is even (the answer is the number after "Q" in the prompt). One {token: Logprob} per sampled token, as vLLM
    returns with logprobs=0."""

    def __init__(self):
        self.tokenizer = StubChatTokenizer()
        self.calls = []

    def get_tokenizer(self):
        return self.tokenizer

    def generate(self, inputs, sampling, **kwargs):
        lora = kwargs.get("lora_request")
        self.calls.append({"prompts": [list(x["prompt_token_ids"]) for x in inputs],
                           "seeds": [sp.seed for sp in sampling], "n": {sp.n for sp in sampling},
                           "logprobs": {getattr(sp, "logprobs", None) for sp in sampling},
                           "lora_path": lora.path, "lora_id": lora.lora_int_id})
        outputs = []
        for x, sp in zip(inputs, sampling):
            answer = re.search(r"Q(\d+)", "".join(chr(t) for t in x["prompt_token_ids"])).group(1)
            completions = []
            for j in range(sp.n):
                rng = random.Random(sp.seed + j)
                ids = [rng.randint(40, 120) for _ in range(rng.randint(2, 6))] + ([EOS] if j else [])
                text = f"so \\boxed{{{answer if (sp.seed + j) % 2 == 0 else 'no'}}}"
                completions.append(SimpleNamespace(
                    index=j, token_ids=ids, text=text, finish_reason="stop" if j else "length",
                    logprobs=[{t: SimpleNamespace(logprob=-0.5 - 0.01 * k)} for k, t in enumerate(ids)]))
            outputs.append(SimpleNamespace(outputs=completions))
        return outputs


class FakeGradingPool:
    """GradingPool stand-in: exact match of the last \\boxed{} with the answer, in process."""

    instances: list = []

    def __init__(self, cfg=None, **kwargs):
        self._counts = {"graded": 0, "timeouts": 0, "crashes": 0}
        FakeGradingPool.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def grade_many(self, completions, answers, detail=False):
        from critic_handoff import data

        out = []
        for completion, answer in zip(completions, answers):
            self._counts["graded"] += 1
            out.append((int(data.last_boxed(completion) == str(answer)), "ok"))
        return out if detail else [score for score, _ in out]

    def counts(self):
        return dict(self._counts)


def install_fake_vllm(monkeypatch) -> None:
    """vllm.SamplingParams and vllm.lora.request.LoRARequest stand-ins (tests never import the real vLLM)."""
    vllm, lora, request = (types.ModuleType(m) for m in ("vllm", "vllm.lora", "vllm.lora.request"))
    vllm.SamplingParams, request.LoRARequest = FakeSamplingParams, FakeLoRARequest
    for module in (vllm, lora, request):
        monkeypatch.setitem(sys.modules, module.__name__, module)
