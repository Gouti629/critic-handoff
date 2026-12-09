from __future__ import annotations

import os

import pytest
import yaml

from critic_handoff import prompts
from critic_handoff.config import resolve_path

# Editing any prompt text or flag must come with a PROMPT_VERSION bump (and a new entry here).
PINNED_FINGERPRINTS = {"v1": "f534a01511952cdd"}


def test_prompt_version_is_bumped_with_prompt_edits():
    assert PINNED_FINGERPRINTS.get(prompts.PROMPT_VERSION) == prompts.prompt_fingerprint(), (
        "prompt texts changed: bump PROMPT_VERSION and pin the new fingerprint in tests/test_prompts.py"
    )


def test_message_builders():
    sys_msg = {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."}
    assert prompts.student_messages("What is 2+2?") == [sys_msg, {"role": "user", "content": "What is 2+2?"}]
    teacher = prompts.teacher_messages("What is 2+2?", "2+2=4. \\boxed{4}")
    assert teacher[0] == sys_msg
    assert teacher[1] == {
        "role": "user",
        "content": "What is 2+2?\n\nHere is a reference solution:\n2+2=4. \\boxed{4}"
                   "\n\nUnderstand the reference, then solve the problem in your own way.",
    }


def test_render_and_encode_turn_thinking_off(stub_tokenizer):
    text = prompts.render(prompts.student_messages("q"), stub_tokenizer)
    assert stub_tokenizer.calls[-1] == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    prompts.check_thinking_off(text)
    ids = prompts.encode(prompts.student_messages("q"), stub_tokenizer)
    assert stub_tokenizer.calls[-1] == {"add_special_tokens": False}
    assert stub_tokenizer.decode(ids) == text


def test_check_thinking_off_rejects_thinking_prompts():
    with pytest.raises(ValueError, match="thinking"):
        prompts.check_thinking_off("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n")


def test_eval_yaml_uses_the_same_system_prompt_and_scorer():
    from critic_handoff import evaluation

    configs = yaml.safe_load(resolve_path("configs/evals.yaml").read_text(encoding="utf-8"))
    assert [c["name"] for c in configs] == ["math500", "gsm8k"]
    for c in configs:
        assert c["system_prompt"] == prompts.SYSTEM_PROMPT
        assert c["scorer"] == "math_verify"
        assert "max_new_tokens" not in c and "samples_per_prompt" not in c
    evaluation.check_eval_configs(configs)


def _qwen3_tokenizer():
    """The real Qwen3 tokenizer at the pinned revision, from the local HF cache or else the Hub; skip if neither."""
    transformers = pytest.importorskip("transformers")
    from critic_handoff.config import load_config

    model = load_config("configs/phase0.yaml")["model"]
    kwargs = {"revision": model["revision"]}
    try:
        return transformers.AutoTokenizer.from_pretrained(model["name"], local_files_only=True, **kwargs)
    except Exception:
        pass
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        pytest.skip("pinned Qwen3 tokenizer not cached and HF_HUB_OFFLINE=1")
    try:
        return transformers.AutoTokenizer.from_pretrained(model["name"], **kwargs)
    except Exception as exc:  # offline, rate-limited, ...
        pytest.skip(f"Qwen3 tokenizer unavailable (offline?): {type(exc).__name__}")


def test_student_prompt_identical_to_eval_anything_format_prompt():
    """prompts.py and eval-anything must render the exact same student prompt with the real Qwen3 template."""
    eval_anything = pytest.importorskip("eval_anything")
    if not hasattr(eval_anything, "__version__"):
        pytest.skip("eval-anything >= 0.2.0 required")
    from eval_anything.evals.generic import GenericEval

    tok = _qwen3_tokenizer()
    configs = yaml.safe_load(resolve_path("configs/evals.yaml").read_text(encoding="utf-8"))
    questions = ["What is $1+1$?", "Natalia sold clips to 48 of her friends in April. How many?\n\nLine two."]
    for c in configs:
        ev = GenericEval(c, think=False)
        for q in questions:
            ours = prompts.render(prompts.student_messages(q), tok)
            theirs = ev.format_prompt({"question": q, "ground_truth": "1", "example_id": "x", "_raw": {}}, tok)
            assert ours == theirs
            prompts.check_thinking_off(ours)
            # token ids sent to vLLM decode back to the exact prompt
            assert tok.decode(prompts.encode(prompts.student_messages(q), tok)) == ours


def test_answer_token_mask_with_real_tokenizer():
    from critic_handoff.scoring import answer_token_mask

    tok = _qwen3_tokenizer()
    text = "First, \\boxed{6} is wrong; 6 x 7 = 42. So the answer is $\\boxed{42}$."
    ids = tok(text, add_special_tokens=False)["input_ids"] + [tok.convert_tokens_to_ids("<|im_end|>")]
    mask = answer_token_mask(ids, tok)
    start = text.rfind("\\boxed")
    first = mask.index(True)
    # token `first` is the one containing the first character of the FINAL \boxed
    assert len(tok.decode(ids[:first])) <= start < len(tok.decode(ids[: first + 1]))
    assert all(mask[first:]) and not any(mask[:first])


def test_a_teacher_prompt_rendered_with_thinking_on_lacks_only_the_empty_think_block(stub_tokenizer):
    messages = prompts.teacher_messages("q", "s")
    on = prompts.render(messages, stub_tokenizer, thinking=True)
    assert stub_tokenizer.calls[-1]["enable_thinking"] is True
    prompts.check_thinking_on(on)
    off = prompts.render(messages, stub_tokenizer)
    assert stub_tokenizer.calls[-1]["enable_thinking"] is False  # the default stays off
    prompts.check_thinking_off(off)
    assert off == on + "<think>\n\n</think>\n\n"
    with pytest.raises(ValueError, match="OFF"):
        prompts.check_thinking_on(off)
    with pytest.raises(ValueError, match="ON"):
        prompts.check_thinking_off(on)
    assert stub_tokenizer.decode(prompts.encode(messages, stub_tokenizer, thinking=True)) == on


def test_the_real_qwen3_template_with_thinking_on_ends_at_the_assistant_header():
    tok = _qwen3_tokenizer()
    messages = prompts.teacher_messages("What is $1+1$?", "1+1=2. \boxed{2}")
    on, off = prompts.render(messages, tok, thinking=True), prompts.render(messages, tok)
    prompts.check_thinking_on(on)
    prompts.check_thinking_off(off)
    assert off == on + "<think>\n\n</think>\n\n"
    assert tok.decode(prompts.encode(messages, tok, thinking=True)) == on
