"""Teacher-forced scoring of fixed completions under two prompts (reused by the training phases).

completion_logits: one forward pass over [left-padded prompt | right-padded completion]; returns the logits
                   that predict each completion token (row t predicts completion token t).
per_token_fkl:     D_t = sum_v p_T(v) (log p_T(v) - log p_S(v)), forward KL(teacher || student) per position,
                   in fp32, chunked over T; plus r_t = log p_T(y_t) - log p_S(y_t) for the sampled tokens.
                   Differentiable: dD_t/d(student logits) = p_S - p_T.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence

import torch


def _base_model(model):
    get_base = getattr(model, "get_base_model", None)  # peft.PeftModel
    return get_base() if callable(get_base) else model


def _supports_logits_to_keep(model) -> bool:
    try:
        return "logits_to_keep" in inspect.signature(_base_model(model).forward).parameters
    except (TypeError, ValueError):
        return False


def _pad_token_id(model) -> int:
    pad = getattr(getattr(model, "config", None), "pad_token_id", None)
    return int(pad) if pad is not None else 0


def build_batch(
    prompt_ids_batch: Sequence[Sequence[int]],
    completion_ids_batch: Sequence[Sequence[int]],
    pad_token_id: int = 0,
) -> dict[str, torch.Tensor | int]:
    """CPU tensors: input_ids/attention_mask (B, P+T), completion_mask (B, T), plus P and T.

    Prompts are left-padded to P (every prompt then ends at column P-1); completions start at column P and
    are right-padded to T.
    """
    if len(prompt_ids_batch) != len(completion_ids_batch):
        raise ValueError(f"{len(prompt_ids_batch)} prompts but {len(completion_ids_batch)} completions")
    if any(len(p) == 0 for p in prompt_ids_batch):
        raise ValueError("empty prompt in batch")
    batch = len(prompt_ids_batch)
    P = max(len(p) for p in prompt_ids_batch)
    T = max((len(c) for c in completion_ids_batch), default=0)
    input_ids = torch.full((batch, P + T), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch, P + T), dtype=torch.long)
    completion_mask = torch.zeros((batch, T), dtype=torch.bool)
    for i, (prompt, completion) in enumerate(zip(prompt_ids_batch, completion_ids_batch)):
        input_ids[i, P - len(prompt) : P] = torch.as_tensor(list(prompt), dtype=torch.long)
        attention_mask[i, P - len(prompt) : P] = 1
        if len(completion):
            input_ids[i, P : P + len(completion)] = torch.as_tensor(list(completion), dtype=torch.long)
            attention_mask[i, P : P + len(completion)] = 1
            completion_mask[i, : len(completion)] = True
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "completion_mask": completion_mask,
        "P": P,
        "T": T,
    }


def completion_targets(completion_ids_batch: Sequence[Sequence[int]], device=None) -> torch.Tensor:
    """Right-padded (B, T) LongTensor of completion tokens (padding = 0; mask it with the completion mask)."""
    T = max((len(c) for c in completion_ids_batch), default=0)
    out = torch.zeros((len(completion_ids_batch), T), dtype=torch.long)
    for i, completion in enumerate(completion_ids_batch):
        if len(completion):
            out[i, : len(completion)] = torch.as_tensor(list(completion), dtype=torch.long)
    return out.to(device) if device is not None else out


def prepare_inputs(
    model, prompt_ids_batch: Sequence[Sequence[int]], completion_ids_batch: Sequence[Sequence[int]]
) -> tuple[dict[str, torch.Tensor | bool], torch.Tensor, int, int]:
    """(forward kwargs, completion mask (B, T) bool, P, T) on the model's device: build_batch plus
    position_ids = (mask.cumsum(-1) - 1).clamp(min=0), so every row sees the positions it would see alone.

    Every teacher-forced pass uses these inputs: completion_logits through the LM head, and critic.ValueModel
    through the backbone alone. Column P-1 is the last prompt token of every row.
    """
    batch = build_batch(prompt_ids_batch, completion_ids_batch, _pad_token_id(model))
    device = next(model.parameters()).device
    attention_mask = batch["attention_mask"].to(device)
    kwargs = {"input_ids": batch["input_ids"].to(device), "attention_mask": attention_mask,
              "position_ids": (attention_mask.cumsum(-1) - 1).clamp(min=0), "use_cache": False}
    return kwargs, batch["completion_mask"].to(device), batch["P"], batch["T"]


def completion_logits(
    model, prompt_ids_batch: Sequence[Sequence[int]], completion_ids_batch: Sequence[Sequence[int]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits (B, T, V) predicting each completion token, and the completion mask (B, T) (bool).

    Prompts are left-padded within the batch and completions appended right-padded; the attention mask hides
    padding and position_ids = (mask.cumsum(-1) - 1).clamp(min=0), so every row sees the positions it would
    see alone. Returns logits[:, P-1 : P-1+T]: row t predicts completion token t.
    """
    kwargs, completion_mask, P, T = prepare_inputs(model, prompt_ids_batch, completion_ids_batch)
    if T == 0:
        vocab = model.get_output_embeddings().weight.shape[0]
        return torch.zeros((len(prompt_ids_batch), 0, vocab), device=completion_mask.device), completion_mask
    if _supports_logits_to_keep(model):
        # Last T+1 positions = columns P-1 .. P+T-1; dropping the final one leaves P-1 .. P+T-2.
        logits = model(**kwargs, logits_to_keep=T + 1).logits[:, :T]
    else:
        logits = model(**kwargs).logits[:, P - 1 : P - 1 + T]
    return logits, completion_mask


def per_token_fkl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Per-token forward KL D_t = sum_v p_T (log p_T - log p_S), and r_t = log p_T(y_t) - log p_S(y_t).

    Inputs are (B, T, V) logits in any dtype; math is done in fp32 on chunks of ``chunk_size`` positions.
    Outputs are fp32 (B, T), zero where ``mask`` is False. ``r`` is None when ``targets`` is not given.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"shape mismatch: {tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}")
    mask = mask.bool()
    T = student_logits.shape[1]
    d_chunks, r_chunks = [], []
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        log_s = torch.log_softmax(student_logits[:, start:end].float(), dim=-1)
        log_t = torch.log_softmax(teacher_logits[:, start:end].float(), dim=-1)
        d_chunks.append((log_t.exp() * (log_t - log_s)).sum(-1))
        if targets is not None:
            idx = targets[:, start:end].long().unsqueeze(-1)
            r_chunks.append((log_t.gather(-1, idx) - log_s.gather(-1, idx)).squeeze(-1))
    if not d_chunks:
        empty = student_logits.new_zeros(mask.shape, dtype=torch.float32)
        return empty, (empty.clone() if targets is not None else None)
    zero = torch.zeros((), dtype=torch.float32, device=student_logits.device)
    D = torch.where(mask, torch.cat(d_chunks, dim=1), zero)
    r = torch.where(mask, torch.cat(r_chunks, dim=1), zero) if targets is not None else None
    return D, r


def answer_token_mask(token_ids: Sequence[int], tokenizer, marker: str = "\\boxed") -> list[bool]:
    """True for tokens at or after the token where the final ``marker`` of the decoded completion starts.

    Uses cumulative per-token decode lengths, L_t = len(decode(token_ids[:t+1])). The first answer token is
    the smallest t with L_t > (char index of the final marker). L_t is non-decreasing, so t is found by
    binary search (O(log T) decodes instead of T).
    """
    ids = list(token_ids)
    if not ids:
        return []
    text = tokenizer.decode(ids, skip_special_tokens=True)
    start = text.rfind(marker)
    if start < 0:
        return [False] * len(ids)

    def decoded_len(t: int) -> int:
        return len(tokenizer.decode(ids[: t + 1], skip_special_tokens=True))

    lo, hi = 0, len(ids) - 1  # decoded_len(len(ids) - 1) == len(text) > start, so an answer exists
    while lo < hi:
        mid = (lo + hi) // 2
        if decoded_len(mid) > start:
            hi = mid
        else:
            lo = mid + 1
    while lo > 0 and decoded_len(lo - 1) > start:  # guard against a non-monotone step (partial UTF-8)
        lo -= 1
    return [t >= lo for t in range(len(ids))]


def load_model(cfg: Mapping, device: str):
    """HF causal LM for scoring: cfg dtype (bf16) and attention implementation (SDPA), in eval mode."""
    import transformers
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, cfg["model"]["dtype"])
    kwargs = {"attn_implementation": cfg["model"]["attn_implementation"], "revision": cfg["model"]["revision"]}
    major_minor = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    # transformers 4.56 renamed torch_dtype -> dtype. Older releases would silently ignore `dtype` and load fp32.
    kwargs["dtype" if major_minor >= (4, 56) else "torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], **kwargs).to(device).eval()
    if model.dtype != dtype:
        raise RuntimeError(f"model loaded as {model.dtype}, expected {dtype}")
    return model
