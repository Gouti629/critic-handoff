#!/usr/bin/env python
"""Check that lm-eval rendered IFEval prompts with Qwen3's thinking switched off.

Qwen3's chat template disables thinking only when apply_chat_template receives enable_thinking=False; it then
ends the generation prompt with an empty think block (prompts.GENERATION_SUFFIX). This scans lm-eval
``--log_samples`` output (samples_ifeval*.jsonl under DIR) and checks every logged prompt for that ending.

usage: python scripts/check_ifeval_prompts.py DIR
exit:  0 every prompt has thinking off; 1 at least one does not; 2 no samples found
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

from critic_handoff.prompts import GENERATION_SUFFIX


def iter_strings(obj: object) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from iter_strings(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from iter_strings(value)


def rendered_prompt(sample: dict) -> str | None:
    """The chat-templated prompt among a logged sample's request arguments (layout varies by lm-eval version)."""
    for text in iter_strings(sample.get("arguments")):
        if "<|im_start|>assistant" in text:
            return text
    return None


def check_dir(directory: str | Path) -> tuple[int, list[str], int]:
    """(prompts with thinking off, descriptions of the others, number of sample files)."""
    files = sorted(Path(directory).rglob("samples_ifeval*.jsonl"))
    n_ok, bad = 0, []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sample = json.loads(line)
            prompt = rendered_prompt(sample)
            if prompt is not None and prompt.endswith(GENERATION_SUFFIX):
                n_ok += 1
            else:
                bad.append(f"{path.name} doc_id={sample.get('doc_id')}: prompt tail {(prompt or '')[-60:]!r}")
    return n_ok, bad, len(files)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    n_ok, bad, n_files = check_dir(argv[0])
    if n_files == 0 or (n_ok == 0 and not bad):
        print(f"check_ifeval_prompts: no samples_ifeval*.jsonl with samples under {argv[0]}", file=sys.stderr)
        return 2
    if bad:
        print(f"check_ifeval_prompts: {len(bad)} prompt(s) without the thinking-off suffix, e.g.:", file=sys.stderr)
        for line in bad[:5]:
            print(f"  {line}", file=sys.stderr)
        return 1
    print(f"check_ifeval_prompts: all {n_ok} prompts end with Qwen3's empty think block (thinking off)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
