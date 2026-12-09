"""Single source of truth for every prompt sent to the model.

Bump PROMPT_VERSION whenever any string or flag below changes. Run outputs record it, and
scripts/promote_phase0.py refuses to promote results produced under a different version. tests/test_prompts.py
pins a fingerprint of the prompt texts for each version, so an edit without a version bump fails the tests.

configs/evals.yaml repeats SYSTEM_PROMPT (eval-anything reads its prompts from YAML); a test asserts that
eval-anything renders exactly student_messages() for the same question.

Thinking is off everywhere (ENABLE_THINKING), with one per-run exception: Phase A's train.teacher_thinking renders
the teacher prompt with Qwen3's thinking mode on (render/encode with thinking=True; check_thinking_on). That is a
config setting, recorded in run_meta and in Phase A's config hash, not a prompt edit: the texts and this module's
default stay as they are.
"""

from __future__ import annotations

import hashlib
import json

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
REFERENCE_HEADER = "\n\nHere is a reference solution:\n"
TEACHER_INSTRUCTION = "\n\nUnderstand the reference, then solve the problem in your own way."

# Qwen3's chat template switches thinking off only through apply_chat_template(enable_thinking=False);
# it then ends the generation prompt with an empty think block.
ENABLE_THINKING = False
GENERATION_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
# With thinking on, the generation prompt stops after the assistant header: the model opens <think> itself.
THINKING_ON_SUFFIX = "<|im_start|>assistant\n"
THINK_OPEN = "<think>"  # Qwen3's think tag (a plain added token: it stays in decoded text)


def student_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def teacher_messages(question: str, solution: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question + REFERENCE_HEADER + solution + TEACHER_INSTRUCTION},
    ]


def render(messages: list[dict[str, str]], tokenizer, thinking: bool = ENABLE_THINKING) -> str:
    """The chat template with the generation prompt; ``thinking`` is Qwen3's enable_thinking (default: off)."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def encode(messages: list[dict[str, str]], tokenizer, thinking: bool = ENABLE_THINKING) -> list[int]:
    """Token ids of ``render(messages, thinking=...)``, exactly as the model sees them (no extra BOS/EOS)."""
    return list(tokenizer(render(messages, tokenizer, thinking), add_special_tokens=False)["input_ids"])


def check_thinking_off(prompt_text: str) -> None:
    """Raise unless a rendered prompt ends with Qwen3's thinking-off generation suffix."""
    if not prompt_text.endswith(GENERATION_SUFFIX):
        raise ValueError(
            "rendered prompt does not end with Qwen3's empty think block, so thinking may be ON. "
            f"Expected suffix {GENERATION_SUFFIX!r}, got tail {prompt_text[-60:]!r}"
        )


def check_thinking_on(prompt_text: str) -> None:
    """Raise unless a rendered prompt ends with Qwen3's thinking-on generation prompt: the assistant header with no
    think block after it (the template adds the empty block only for enable_thinking=False)."""
    if not prompt_text.endswith(THINKING_ON_SUFFIX):
        raise ValueError(
            "rendered prompt does not end with Qwen3's bare assistant header, so thinking may be OFF. "
            f"Expected suffix {THINKING_ON_SUFFIX!r}, got tail {prompt_text[-60:]!r}"
        )


def prompt_fingerprint() -> str:
    payload = json.dumps(
        {
            "system": SYSTEM_PROMPT,
            "reference_header": REFERENCE_HEADER,
            "teacher_instruction": TEACHER_INSTRUCTION,
            "enable_thinking": ENABLE_THINKING,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
