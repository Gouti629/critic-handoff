"""vLLM engine and batched sampling. LoRA-ready: pass ``enable_lora=True`` and a per-call ``lora_path``.

Seeding: ``generate`` accepts one seed for every prompt or one seed per prompt. vLLM gives the n samples of a
seeded request the seeds seed, seed+1, ..., seed+n-1. Phase 0 derives per-prompt seeds from the prompt ID
(config.derive_seed), so a prompt's samples do not depend on batch composition or on resuming. vLLM handles
seeded requests with a per-request generator, which costs some throughput in exchange for reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import logging
import numbers
import os
import time
from collections.abc import Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

_ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


class ContextLengthError(ValueError):
    """A prompt leaves less than max_new_tokens before engine.max_model_len."""


def check_prompts_fit(prompt_ids_batch: Sequence[Sequence[int]], names: Sequence[str], max_new_tokens: int,
                      max_model_len: int) -> int:
    """Raise ContextLengthError unless every prompt satisfies len(prompt) + max_new_tokens <= max_model_len. vLLM
    would stop a longer one at the context limit (finish_reason "length" before max_new_tokens): a truncation the
    rule "graded as it is" never meant, which biases its reward. Returns the longest prompt's length."""
    budget = max_model_len - max_new_tokens
    over = [(name, len(ids)) for name, ids in zip(names, prompt_ids_batch) if len(ids) > budget]
    if over:
        raise ContextLengthError(f"{len(over)} prompts are longer than engine.max_model_len - max_new_tokens = "
                                 f"{max_model_len} - {max_new_tokens} = {budget} tokens: {over[:5]}. Their "
                                 "rollouts would be cut at the context limit; raise engine.max_model_len.")
    return max((len(ids) for ids in prompt_ids_batch), default=0)


def _sha16(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def rollout_sha(rows: Iterable[Mapping]) -> str:
    """A step's rollouts in one hash: sha256 (first 16 hex) over (prompt_id, sample_idx, completion_token_ids) of
    every rollout, sorted by (prompt_id, sample_idx), so it does not depend on the order rows are stored in. Two
    runs sampled the same batch exactly when their hashes are equal (common random numbers across arms)."""
    keyed = sorted((str(r["prompt_id"]), int(r["sample_idx"]), [int(t) for t in r["completion_token_ids"]])
                   for r in rows)
    return _sha16(keyed)


def prompt_ids_sha(prompt_ids: Iterable[str]) -> str:
    """sha256 (first 16 hex) over a step's distinct prompt ids, sorted."""
    return _sha16(sorted({str(i) for i in prompt_ids}))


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


def adapter_sha256(adapter_path: str | os.PathLike) -> str:
    """sha256 of a LoRA adapter directory's weights file (identifies the exact weights vLLM is given)."""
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
    return h.hexdigest()


def lora_request(adapter_path: str | os.PathLike):
    """LoRARequest whose int id is stable for a given path + weights, and changes when weights change."""
    from vllm.lora.request import LoRARequest

    path = os.path.abspath(adapter_path)
    digest = adapter_sha256(path)
    lora_id = int(hashlib.sha256(f"{path}|{digest}".encode()).hexdigest()[:8], 16) % (2**31 - 1) + 1
    return LoRARequest(f"{os.path.basename(path) or 'adapter'}-{digest[:8]}", lora_id, path)


def _sampled_logprobs(completion) -> list[float]:
    """Log-prob of each sampled token, from a completion generated with SamplingParams(logprobs=0).

    vLLM returns one {token_id: Logprob} mapping per generated token; with logprobs=0 it holds just the sampled
    token. (vLLM computes these from the raw logits; at temperature 1 and top_p 1 they are the sampling
    distribution's.)
    """
    token_ids, entries = list(completion.token_ids), completion.logprobs
    if entries is None or len(entries) != len(token_ids):
        got = None if entries is None else len(entries)
        raise RuntimeError(f"vLLM returned {got} log-prob entries for {len(token_ids)} sampled tokens")
    out = []
    for token, entry in zip(token_ids, entries):
        try:
            value = entry[token]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"vLLM log-probs have no entry for the sampled token {token}") from None
        out.append(float(getattr(value, "logprob", value)))
    return out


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
    return_logprobs: bool = False,
) -> Rollouts:
    """Sample ``n`` completions per prompt in ONE ``llm.generate`` call.

    prompts: strings, or token-id lists (sent as TokensPrompt, so scoring later sees identical tokens).
    seed: one int for all prompts, one int per prompt, or None (engine seed only).
    Returns, per prompt, a list of ``{"text", "token_ids", "finish_reason"}`` (``.stats`` has throughput).
    return_logprobs=True samples with SamplingParams(logprobs=0) and adds ``"logprobs"``: the sampler's
    log-prob of each sampled token.
    """
    from vllm import SamplingParams

    extra = {"logprobs": 0} if return_logprobs else {}

    def params(s: int | None) -> SamplingParams:
        return SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=s, **extra)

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
            sample_out = {"text": completion.text, "token_ids": token_ids, "finish_reason": completion.finish_reason}
            if return_logprobs:
                sample_out["logprobs"] = _sampled_logprobs(completion)
            samples.append(sample_out)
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
    *,
    return_logprobs: bool = False,
) -> Rollouts:
    """generate() with temperature, top_p and max_new_tokens taken from cfg["sampling"]."""
    s = cfg["sampling"]
    return generate(
        llm, prompts, n, seed, s["max_new_tokens"], lora_path, temperature=s["temperature"], top_p=s["top_p"],
        return_logprobs=return_logprobs,
    )
