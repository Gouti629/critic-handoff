"""Checkpoints for LoRA training: adapters (PEFT format), resume states and the Phase B fork state.

  adapters/step_XXXX/   adapter_config.json + adapter_model.safetensors (PEFT save_pretrained): vLLM loads it
                        through rollout.lora_request, evaluation.eval_checkpoint(adapter_path=...) evaluates it.
  resume/, fork_stepXXXX/
                        adapter/ + optimizer.pt + scheduler.pt + rng.pt (torch, CUDA/HIP, python, numpy) +
                        state.json (step, arm, seed, config hash, ...). state.json is written last: a directory
                        without it is incomplete and is never loaded.

save_state/load_state take a PEFT model (its trainable adapter goes to adapter/) or any object with
save_checkpoint_weights(dir) / load_checkpoint_weights(dir), such as critic.ValueModel (adapter "v" + value head).

Directories are written as <name>.tmp and renamed into place. A previous version is first renamed to <name>.old
and deleted after the swap, so a crash leaves either the old or the new version; read_state_meta() puts the old
one back if the crash hit between the two renames.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_SUBDIR = "adapter"
STATE_FILE = "state.json"


def _sibling(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def _fresh_tmp(final: Path) -> Path:
    tmp = _sibling(final, ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    return tmp


def _replace_dir(tmp: Path, final: Path) -> None:
    old = _sibling(final, ".old")
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        os.replace(final, old)
    os.replace(tmp, final)
    if old.exists():
        shutil.rmtree(old)


def recover(final: str | os.PathLike) -> None:
    """Repair an interrupted directory swap: restore <final>.old if <final> is missing, drop leftovers."""
    final = Path(final)
    old, tmp = _sibling(final, ".old"), _sibling(final, ".tmp")
    if not final.exists() and old.exists():
        os.replace(old, final)
    for leftover in (old, tmp):
        if leftover.exists():
            shutil.rmtree(leftover)


def write_dir_atomic(path: str | os.PathLike, write: Callable[[Path], None]) -> Path:
    """Run ``write(tmp_dir)`` on a fresh <path>.tmp, then swap it into place (see the module docstring)."""
    path = Path(path)
    tmp = _fresh_tmp(path)
    tmp.mkdir(parents=True)
    write(tmp)
    _replace_dir(tmp, path)
    return path


def save_adapter(model, path: str | os.PathLike, atomic: bool = True,
                 selected_adapters: Sequence[str] | None = None) -> Path:
    """PEFT save_pretrained (safetensors) of the trainable adapter into ``path``. ``selected_adapters`` (e.g.
    ["default"]) saves only those: next to Phase B's critic adapter "v", vLLM's directory must hold the policy
    alone ("default" is written at the directory's root)."""
    path = Path(path)
    target = _fresh_tmp(path) if atomic else path
    # save_embedding_layers=False: only LoRA weights are trained; this also skips PEFT's vocabulary check.
    kwargs = {"selected_adapters": list(selected_adapters)} if selected_adapters is not None else {}
    model.save_pretrained(str(target), safe_serialization=True, save_embedding_layers=False, **kwargs)
    if atomic:
        _replace_dir(target, path)
    return path


def adapter_parameter_names(model, adapter_name: str = "default") -> list[str]:
    """Names of one adapter's LoRA parameters (PEFT names them ...lora_A.<adapter>.weight)."""
    pattern = re.compile(rf"\.lora_[A-Za-z_]+\.{re.escape(adapter_name)}(\.|$)")
    return [n for n, _ in model.named_parameters() if pattern.search(n)]


def load_adapter_weights(model, adapter_dir: str | os.PathLike, adapter_name: str = "default") -> None:
    """Load a saved adapter's weights into adapter ``adapter_name`` of a PEFT model with the same LoRA layout."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(str(Path(adapter_dir) / ADAPTER_WEIGHTS))
    lora_params = adapter_parameter_names(model, adapter_name)
    if len(state) != len(lora_params):
        raise RuntimeError(f"{adapter_dir}: {len(state)} saved tensors for {len(lora_params)} LoRA parameters of "
                           f"adapter {adapter_name!r}")
    result = set_peft_model_state_dict(model, state, adapter_name=adapter_name)
    unexpected = list(getattr(result, "unexpected_keys", None) or [])
    if unexpected:
        raise RuntimeError(f"{adapter_dir}: tensors that match no LoRA parameter: {unexpected[:5]}")


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():  # also ROCm/HIP, which reuses torch.cuda
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Mapping) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_state(path: str | os.PathLike, *, model, optimizer, scheduler, meta: Mapping) -> Path:
    """Everything needed to continue training exactly: adapter, optimizer, scheduler, RNG and ``meta``."""
    path = Path(path)
    tmp = _fresh_tmp(path)
    tmp.mkdir(parents=True)
    if hasattr(model, "save_checkpoint_weights"):
        model.save_checkpoint_weights(tmp / ADAPTER_SUBDIR)
    else:
        save_adapter(model, tmp / ADAPTER_SUBDIR, atomic=False)
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    torch.save(scheduler.state_dict(), tmp / "scheduler.pt")
    torch.save(rng_state(), tmp / "rng.pt")
    (tmp / STATE_FILE).write_text(json.dumps(dict(meta), indent=2, default=str) + "\n", encoding="utf-8")
    _replace_dir(tmp, path)
    return path


def read_state_meta(path: str | os.PathLike) -> dict | None:
    """state.json of a complete state directory, or None when there is none."""
    path = Path(path)
    recover(path)
    state_file = path / STATE_FILE
    if not state_file.is_file():
        return None
    return json.loads(state_file.read_text(encoding="utf-8"))


def load_state(path: str | os.PathLike, *, model, optimizer, scheduler) -> dict:
    """Restore a save_state() directory into existing model/optimizer/scheduler objects; returns its meta."""
    path = Path(path)
    meta = read_state_meta(path)
    if meta is None:
        raise FileNotFoundError(f"no complete training state in {path}")
    if hasattr(model, "load_checkpoint_weights"):
        model.load_checkpoint_weights(path / ADAPTER_SUBDIR)
    else:
        load_adapter_weights(model, path / ADAPTER_SUBDIR)
    # Our own files: weights_only=False is needed for the python/numpy RNG states.
    optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu", weights_only=False))
    scheduler.load_state_dict(torch.load(path / "scheduler.pt", map_location="cpu", weights_only=False))
    set_rng_state(torch.load(path / "rng.pt", map_location="cpu", weights_only=False))
    return meta
