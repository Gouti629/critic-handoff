"""vLLM engine and batched sampling. LoRA-ready: pass ``enable_lora=True`` and a per-call ``lora_path``.

Seeding: ``generate`` accepts one seed for every prompt or one seed per prompt. vLLM gives the n samples of a
seeded request the seeds seed, seed+1, ..., seed+n-1. Phase 0 derives per-prompt seeds from the prompt ID
(config.derive_seed), so a prompt's samples do not depend on batch composition or on resuming. vLLM handles
seeded requests with a per-request generator, which costs some throughput in exchange for reproducibility.
"""

from __future__ import annotations

import hashlib
import logging
import numbers
import os
import time
from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)

_ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


class Rollouts(list):
    """What generate() returns: one list of samples per prompt. Throughput stats are in ``.stats``."""

    stats: dict


def make_llm(cfg: Mapping, enable_lora: bool = False):
    """vllm.LLM configured from cfg (bf16, max_model_len, gpu_memory_utilization, seed, prefix caching)."""
    from vllm import LLM

    model, engine = cfg["model"], cfg["engine"]
    kwargs = {
        "model": model["name"],
        "revision": model["revision"],
        "tokenizer_revision": model["revision"],  # tokenizer + chat template from the same pinned commit
        "dtype": model["dtype"],
        "gpu_memory_utilization": engine["gpu_memory_utilization"],
        "max_model_len": engine["max_model_len"],
        "seed": cfg["sampling"]["seed"],
        "enable_prefix_caching": engine["enable_prefix_caching"],
    }
    if enable_lora:
        kwargs.update(enable_lora=True, max_lora_rank=engine["max_lora_rank"])
    kwargs.update(engine.get("extra_kwargs") or {})
    logger.info("starting vLLM: %s", kwargs)
    return LLM(**kwargs)


def lora_request(adapter_path: str | os.PathLike):
    """LoRARequest whose int id is stable for a given path + weights, and changes when weights change."""
    from vllm.lora.request import LoRARequest

    path = os.path.abspath(adapter_path)
    weights = next(
        (os.path.join(path, f) for f in _ADAPTER_WEIGHT_FILES if os.path.isfile(os.path.join(path, f))), None
    )
    if weights is None:
        raise FileNotFoundError(f"no {' or '.join(_ADAPTER_WEIGHT_FILES)} in LoRA adapter dir {path}")
    h = hashlib.sha256()
    with open(weights, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    digest = h.hexdigest()
    lora_id = int(hashlib.sha256(f"{path}|{digest}".encode()).hexdigest()[:8], 16) % (2**31 - 1) + 1
    return LoRARequest(f"{os.path.basename(path) or 'adapter'}-{digest[:8]}", lora_id, path)


def generate(
    llm,
    prompts: Sequence[str | Sequence[int]],
    n: int,
    seed: int | Sequence[int] | None,
    max_tokens: int,
    lora_path: str | os.PathLike | None = None,
    *,
    temperature: float,
    top_p: float,
    use_tqdm: bool = True,
) -> Rollouts:
    """Sample ``n`` completions per prompt in ONE ``llm.generate`` call.

    prompts: strings, or token-id lists (sent as TokensPrompt, so scoring later sees identical tokens).
    seed: one int for all prompts, one int per prompt, or None (engine seed only).
    Returns, per prompt, a list of ``{"text", "token_ids", "finish_reason"}`` (``.stats`` has throughput).
    """
    from vllm import SamplingParams

    def params(s: int | None) -> SamplingParams:
        return SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=s)

    if seed is None or isinstance(seed, numbers.Integral):
        sampling = params(None if seed is None else int(seed))
    else:
        seeds = list(seed)
        if len(seeds) != len(prompts):
            raise ValueError(f"{len(seeds)} seeds for {len(prompts)} prompts")
        sampling = [params(int(s)) for s in seeds]

    inputs = [p if isinstance(p, str) else {"prompt_token_ids": [int(t) for t in p]} for p in prompts]
    kwargs = {"use_tqdm": use_tqdm}
    if lora_path is not None:
        kwargs["lora_request"] = lora_request(lora_path)

    start = time.perf_counter()
    outputs = llm.generate(inputs, sampling, **kwargs) if inputs else []
    seconds = time.perf_counter() - start

    result = Rollouts()
    new_tokens = 0
    for out in outputs:
        samples = []
        for completion in sorted(out.outputs, key=lambda c: c.index):
            token_ids = list(completion.token_ids)
            new_tokens += len(token_ids)
            samples.append(
                {"text": completion.text, "token_ids": token_ids, "finish_reason": completion.finish_reason}
            )
        result.append(samples)
    if len(result) != len(prompts):
        raise RuntimeError(f"vLLM returned {len(result)} outputs for {len(prompts)} prompts")

    result.stats = {
        "prompts": len(prompts),
        "samples": sum(len(s) for s in result),
        "new_tokens": new_tokens,
        "seconds": seconds,
        "new_tokens_per_s": new_tokens / seconds if seconds > 0 else 0.0,
    }
    logger.info(
        "generated %d samples for %d prompts: %d new tokens in %.1fs (%.0f new tokens/s)",
        result.stats["samples"], len(prompts), new_tokens, seconds, result.stats["new_tokens_per_s"],
    )
    return result


def sample(
    llm,
    prompts: Sequence[str | Sequence[int]],
    cfg: Mapping,
    n: int,
    seed: int | Sequence[int] | None,
    lora_path: str | os.PathLike | None = None,
) -> Rollouts:
    """generate() with temperature, top_p and max_new_tokens taken from cfg["sampling"]."""
    s = cfg["sampling"]
    return generate(
        llm, prompts, n, seed, s["max_new_tokens"], lora_path, temperature=s["temperature"], top_p=s["top_p"]
    )
