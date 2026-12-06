"""The sideways critic: a value model V(s_t) for the Phase A policy, on the same frozen base model.

    V(s_t) = w . fp32(h_{P-1+t}) + b

h is the backbone's final-norm hidden state with LoRA adapter "v" active. Only the decoder stack runs (under
PEFT, the inner Qwen3Model): never the LM head, never the 151k-vocab logits. Inputs are the student prompt and
the completion, prepared exactly as scoring.completion_logits prepares them (scoring.prepare_inputs: prompt
left-padded, completion right-padded, position_ids from the attention mask). V(s_t) for completion token t is read
at the position BEFORE token t, so V(s_0) is the last prompt token and T completion tokens get T values, aligned
like completion_logits (column t <-> completion token t). The teacher prompt is never used: the critic is not
privileged.

Adapter "v" has the policy's LoRA settings (train_opsd.lora_config), fp32 weights, a seeded A and B = 0. The head
(hidden_size -> 1, fp32) starts with weight 0 and bias = the filtered pool's mean p_hat, so V starts there
everywhere.

Phase B puts "v" next to the policy adapter "pi" in one model, so nothing here assumes "v" is the only adapter.
`activated()` switches to "v" and back, and undoes PEFT's set_adapter side effect on requires_grad (it freezes
every adapter but the active one; a parameter frozen between forward and backward silently gets no gradient).
Run a training forward AND its backward inside `activated()`: gradient checkpointing recomputes the forward during
backward, with whatever adapter is active then.

Checkpoints (save/load): adapter_config.json + adapter_model.safetensors (PEFT's key format) + value_head.*. The
adapter is saved with an exact key mapping instead of PEFT's get_peft_model_state_dict, which strips the adapter
name with str.replace(".v", "") and so also turns ".v_proj" into "_proj".
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import torch

from critic_handoff import checkpoint, scoring

ADAPTER = "v"
HEAD_WEIGHTS = "value_head.safetensors"
HEAD_CONFIG = "value_head.json"


def backbone(model) -> torch.nn.Module:
    """The decoder stack (embeddings, layers, final norm) of a causal LM, PEFT-wrapped or not; no LM head."""
    base = scoring._base_model(model)
    get_decoder = getattr(base, "get_decoder", None)
    decoder = get_decoder() if callable(get_decoder) else getattr(base, "model", None)
    if decoder is None or decoder is base or not hasattr(decoder, "norm") or not hasattr(decoder, "layers"):
        raise TypeError(f"cannot find the decoder stack (with .layers and .norm) of {type(base).__name__}")
    return decoder


def _active_adapter(model) -> str:
    active = getattr(model, "active_adapters", None)
    if callable(active):
        active = active()
    if isinstance(active, str):
        return active
    if isinstance(active, (list, tuple)) and len(active) == 1:
        return active[0]
    raise RuntimeError(f"expected exactly one active adapter, got {active!r}")


def _lora_flags(model) -> list[tuple[torch.nn.Parameter, bool]]:
    return [(p, p.requires_grad) for n, p in model.named_parameters() if "lora_" in n]


def _restore_flags(flags: Sequence[tuple[torch.nn.Parameter, bool]]) -> None:
    for p, flag in flags:
        p.requires_grad_(flag)


class ValueModel:
    """Adapter "v" + a linear value head on a PeftModel. Build with create() (fresh) or from_dir() (saved)."""

    def __init__(self, model, head: torch.nn.Linear, adapter: str = ADAPTER):
        if adapter not in getattr(model, "peft_config", {}):
            raise ValueError(f"the model has no adapter {adapter!r}")
        self.model, self.head, self.adapter = model, head, adapter
        self.backbone = backbone(model)
        prefix = re.compile(rf"(\.lora_[A-Za-z_]+)\.{re.escape(adapter)}(?=\.|$)")
        names = checkpoint.adapter_parameter_names(model, adapter)
        if not names:
            raise RuntimeError(f"adapter {adapter!r} has no LoRA parameters")
        params = dict(model.named_parameters())
        # saved key (PEFT format, adapter name removed) -> parameter
        self._state = {prefix.sub(r"\1", n): params[n] for n in names}

    # -- construction

    @classmethod
    def create(cls, model, lora_config, *, seed: int, head_bias: float, adapter: str = ADAPTER,
               gradient_checkpointing: bool = True) -> ValueModel:
        """A fresh critic on ``model``: a plain causal LM (wrapped with PEFT here, base frozen) or a PeftModel that
        may hold other adapters (Phase B: "pi"), which stay as they are. A is drawn under torch.manual_seed(seed),
        B = 0, LoRA weights fp32; head weight 0, bias ``head_bias``."""
        from peft import PeftModel, get_peft_model

        if isinstance(model, PeftModel) and adapter in model.peft_config:
            raise ValueError(f"the model already has an adapter named {adapter!r}")
        # PEFT draws A on the CPU generator; fork it so the caller's RNG streams are not reset by the seed.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
            torch.manual_seed(seed)
            if isinstance(model, PeftModel):
                flags = _lora_flags(model)
                model.add_adapter(adapter, lora_config)  # not activated; may re-run set_adapter on the layers
                _restore_flags(flags)
            else:
                model.requires_grad_(False)
                model = get_peft_model(model, lora_config, adapter_name=adapter)
        decoder = backbone(model)
        device = next(decoder.parameters()).device
        head = torch.nn.Linear(decoder.config.hidden_size, 1, device=device, dtype=torch.float32)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.fill_(float(head_bias))
        vm = cls(model, head, adapter)
        vm._make_trainable()
        if any(bool(p.detach().ne(0).any()) for key, p in vm._state.items() if ".lora_B" in key):
            raise RuntimeError(f"a fresh LoRA B matrix of adapter {adapter!r} is not zero")
        vm._prepare(gradient_checkpointing)
        return vm

    @classmethod
    def from_dir(cls, model, path: str | os.PathLike, *, adapter: str = ADAPTER,
                 gradient_checkpointing: bool = True) -> ValueModel:
        """A saved critic (save()) added to ``model`` (plain causal LM or PeftModel, e.g. one holding "pi")."""
        from peft import LoraConfig

        config = LoraConfig.from_pretrained(str(path))
        head_cfg = json.loads((Path(path) / HEAD_CONFIG).read_text(encoding="utf-8"))
        vm = cls.create(model, config, seed=0, head_bias=0.0, adapter=adapter,
                        gradient_checkpointing=gradient_checkpointing)
        if head_cfg.get("hidden_size") not in (None, vm.head.in_features):
            raise RuntimeError(f"{path}: a value head for hidden_size {head_cfg['hidden_size']}, but the model's is "
                               f"{vm.head.in_features}")
        vm.load(path)
        return vm

    def _make_trainable(self) -> None:
        for p in self._state.values():
            p.data = p.data.float()
            p.requires_grad_(True)
        for p in self.head.parameters():
            p.requires_grad_(True)

    def _prepare(self, gradient_checkpointing: bool) -> None:
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.config.use_cache = False
        self.model.eval()

    # -- parameters

    def adapter_parameters(self) -> list[torch.nn.Parameter]:
        return list(self._state.values())

    def head_parameters(self) -> list[torch.nn.Parameter]:
        return list(self.head.parameters())

    def parameters(self) -> list[torch.nn.Parameter]:
        return [*self.adapter_parameters(), *self.head_parameters()]

    # -- forward

    @contextlib.contextmanager
    def activated(self) -> Iterator[ValueModel]:
        """Adapter "v" active inside the block, the previous adapter after it; requires_grad left as it was."""
        previous = _active_adapter(self.model)
        if previous == self.adapter:
            yield self
            return
        flags = _lora_flags(self.model)
        self.model.set_adapter(self.adapter)
        _restore_flags(flags)
        try:
            yield self
        finally:
            self.model.set_adapter(previous)
            _restore_flags(flags)

    def _hidden(self, kwargs: Mapping) -> torch.Tensor:
        return self.backbone(**kwargs).last_hidden_state

    def values(self, prompt_ids_batch: Sequence[Sequence[int]], completion_ids_batch: Sequence[Sequence[int]], *,
               grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """(V (B, T) fp32, completion mask (B, T) bool): V[:, t] = V(s_t), from the position before token t.

        grad=True builds the graph (train mode: HF applies gradient checkpointing) and must run inside
        ``activated()``, together with its backward. grad=False activates "v" itself, under no_grad. Masked
        positions hold V of a zero hidden state (= the bias); use the mask.
        """
        if not grad:
            with torch.no_grad(), self.activated():
                return self._values(prompt_ids_batch, completion_ids_batch, grad=False)
        if _active_adapter(self.model) != self.adapter:
            raise RuntimeError(f"values(grad=True) needs adapter {self.adapter!r} active: run the forward and its "
                               "backward inside `with value_model.activated():` (gradient checkpointing recomputes "
                               "the forward during backward, with whatever adapter is active then)")
        if not all(p.requires_grad for p in self._state.values()):
            raise RuntimeError(f"adapter {self.adapter!r} has frozen LoRA parameters: they would get no gradient")
        return self._values(prompt_ids_batch, completion_ids_batch, grad=True)

    def _values(self, prompt_ids_batch, completion_ids_batch, *, grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.train(grad)
        kwargs, mask, P, T = scoring.prepare_inputs(self.model, prompt_ids_batch, completion_ids_batch)
        h = self._hidden(kwargs)[:, P - 1 : P - 1 + T]
        # Zero the padded positions: their hidden states never reach the head's gradient (0 * nan would).
        h = torch.where(mask.unsqueeze(-1), h, torch.zeros((), dtype=h.dtype, device=h.device))
        return self.head(h.to(self.head.weight.dtype)).squeeze(-1), mask

    def state_values(self, prompt_ids_batch: Sequence[Sequence[int]]) -> torch.Tensor:
        """V(s_0) per prompt, (B,) fp32, from a forward pass over the prompts alone (no grad)."""
        with torch.no_grad(), self.activated():
            self.model.eval()
            kwargs, _, P, _ = scoring.prepare_inputs(self.model, prompt_ids_batch, [[] for _ in prompt_ids_batch])
            h = self._hidden(kwargs)[:, P - 1]
            return self.head(h.to(self.head.weight.dtype)).squeeze(-1)

    # -- checkpoints

    def save(self, path: str | os.PathLike) -> Path:
        """adapter_config.json + adapter_model.safetensors (adapter "v", PEFT key format) + value_head.*"""
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file({k: p.detach().cpu().contiguous() for k, p in self._state.items()},
                  str(path / checkpoint.ADAPTER_WEIGHTS))
        self.model.peft_config[self.adapter].save_pretrained(str(path))
        save_file({"weight": self.head.weight.detach().cpu().contiguous(),
                   "bias": self.head.bias.detach().cpu().contiguous()}, str(path / HEAD_WEIGHTS))
        (path / HEAD_CONFIG).write_text(json.dumps({"adapter": self.adapter, "hidden_size": self.head.in_features,
                                                    "dtype": str(self.head.weight.dtype)}, indent=2) + "\n",
                                        encoding="utf-8")
        return path

    def load(self, path: str | os.PathLike) -> None:
        """Weights of a save() directory into this critic's adapter and head (same LoRA layout)."""
        from safetensors.torch import load_file

        path = Path(path)
        state = load_file(str(path / checkpoint.ADAPTER_WEIGHTS))
        missing, unexpected = sorted(set(self._state) - set(state)), sorted(set(state) - set(self._state))
        if missing or unexpected:
            raise RuntimeError(f"{path}: adapter tensors do not match adapter {self.adapter!r}: missing "
                               f"{missing[:3]}, unexpected {unexpected[:3]}")
        head = load_file(str(path / HEAD_WEIGHTS))
        with torch.no_grad():
            for key, p in self._state.items():
                if tuple(state[key].shape) != tuple(p.shape):
                    raise RuntimeError(f"{path}: {key} has shape {tuple(state[key].shape)}, expected {tuple(p.shape)}")
                p.copy_(state[key].to(dtype=p.dtype))
            for name in ("weight", "bias"):
                target = getattr(self.head, name)
                if tuple(head[name].shape) != tuple(target.shape):
                    raise RuntimeError(f"{path}: value head {name} has shape {tuple(head[name].shape)}")
                target.copy_(head[name].to(dtype=target.dtype))

    # checkpoint.save_state / load_state protocol (resume states)
    def save_checkpoint_weights(self, path: str | os.PathLike) -> None:
        self.save(path)

    def load_checkpoint_weights(self, path: str | os.PathLike) -> None:
        self.load(path)
