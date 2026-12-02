from __future__ import annotations

import json

from conftest import load_script
from critic_handoff.prompts import GENERATION_SUFFIX

check = load_script("check_ifeval_prompts")

GOOD = "<|im_start|>user\nWrite a haiku.<|im_end|>\n" + GENERATION_SUFFIX
BAD = "<|im_start|>user\nWrite a haiku.<|im_end|>\n<|im_start|>assistant\n"


def write_samples(path, prompts_and_layouts):
    lines = []
    for i, (prompt, layout) in enumerate(prompts_and_layouts):
        if layout == "new":  # lm-eval >= 0.4.9: {"gen_args_0": {"arg_0": prompt, "arg_1": {...}}}
            arguments = {"gen_args_0": {"arg_0": prompt, "arg_1": {"until": [], "max_gen_toks": 1024}}}
        else:  # older: [[prompt, {...}]]
            arguments = [[prompt, {"until": []}]]
        lines.append(json.dumps({"doc_id": i, "doc": {"prompt": "Write a haiku."}, "arguments": arguments}))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_all_prompts_thinking_off(tmp_path):
    write_samples(tmp_path / "Qwen__Qwen3-1.7B" / "samples_ifeval_2026.jsonl", [(GOOD, "new"), (GOOD, "old")])
    assert check.check_dir(tmp_path)[:2] == (2, [])
    assert check.main([str(tmp_path)]) == 0


def test_a_thinking_prompt_fails(tmp_path):
    write_samples(tmp_path / "m" / "samples_ifeval_2026.jsonl", [(GOOD, "new"), (BAD, "new")])
    n_ok, bad, n_files = check.check_dir(tmp_path)
    assert (n_ok, len(bad), n_files) == (1, 1, 1)
    assert check.main([str(tmp_path)]) == 1


def test_no_samples(tmp_path):
    assert check.main([str(tmp_path)]) == 2
