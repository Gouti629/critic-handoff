"""Single source of truth for every prompt sent to the model.

Bump PROMPT_VERSION whenever any string or flag below changes. Run outputs record it, and
scripts/promote_phase0.py refuses to promote results produced under a different version. tests/test_prompts.py
pins a fingerprint of the prompt texts for each version, so an edit without a version bump fails the tests.

configs/evals.yaml repeats SYSTEM_PROMPT (eval-anything reads its prompts from YAML); a test asserts that
eval-anything renders exactly student_messages() for the same question.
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


def render(messages: list[dict[str, str]], tokenizer) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=ENABLE_THINKING
    )


def encode(messages: list[dict[str, str]], tokenizer) -> list[int]:
    """Token ids of ``render(messages)``, exactly as the model sees them (no extra BOS/EOS)."""
    return list(tokenizer(render(messages, tokenizer), add_special_tokens=False)["input_ids"])


def check_thinking_off(prompt_text: str) -> None:
    """Raise unless a rendered prompt ends with Qwen3's thinking-off generation suffix."""
    if not prompt_text.endswith(GENERATION_SUFFIX):
        raise ValueError(
            "rendered prompt does not end with Qwen3's empty think block, so thinking may be ON. "
            f"Expected suffix {GENERATION_SUFFIX!r}, got tail {prompt_text[-60:]!r}"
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
