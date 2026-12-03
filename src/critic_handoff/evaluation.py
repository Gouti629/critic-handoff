"""Checkpoint evaluation through eval-anything's Python API (step-0 baseline now, LoRA checkpoints later).

eval_checkpoint() runs eval-anything's ``quick_eval`` on a vLLM engine from rollout.make_llm, or on one the
caller already holds (e.g. a training loop's rollout engine). Evals therefore use the same engine settings
as rollouts, and later phases can evaluate adapters without loading a second engine. For a LoRA checkpoint,
pass ``adapter_path``; the engine must be built with ``enable_lora=True``, which make_llm does here.

eval-anything 0.2 API, read from its source (runner.py), not assumed:
  quick_eval(model, tokenizer=None, eval_configs="default", limit=50, batch_size="default",
             max_new_tokens=512, temperature=0.0, pass_k=None, think=False, output_dir=None, callback=None,
             samples_per_prompt=1, seed=None, top_p=1.0, lora_path=None) -> {eval_name: result}
  - limit defaults to 50, so it is ALWAYS passed explicitly (None = the full eval set).
  - batch_size="all" sends every prompt of an eval in one generate call.
  - seed and top_p go to vLLM SamplingParams; lora_path builds a LoRARequest (engine needs enable_lora).
  - code_exec evals ignore samples_per_prompt (one sample per prompt -> pass@1).
  - with output_dir set it writes quick_eval_<timestamp>.json holding results and every sample's text.
  - eval configs have no revision key: GenericEval.load_data calls datasets.load_dataset without one, which
    reads the Hub's default branch. pinned_eval_datasets() closes that gap (see its docstring).
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform as _std_platform
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from critic_handoff import prompts, rollout
from critic_handoff.config import dataset_revisions, resolve_path

logger = logging.getLogger(__name__)

MIN_EVAL_ANYTHING = (0, 2, 0)
# Set in configs/base.yaml and passed in by eval_checkpoint; an eval YAML must not override them.
_CONFIG_OWNED_KEYS = ("max_new_tokens", "samples_per_prompt")
_DOCKER_IMAGE = "python:3.11-slim"  # the image eval-anything's docker sandbox runs code in


class SandboxError(RuntimeError):
    """No usable sandbox for model-generated code."""


def _require_eval_anything() -> None:
    import eval_anything

    found = getattr(eval_anything, "__version__", "0.1.0")
    parts = tuple(int(p) for p in found.split("+")[0].split(".")[:3] if p.isdigit())
    if parts < MIN_EVAL_ANYTHING:
        raise ImportError(f"eval-anything >= 0.2.0 is required (found {found}); reinstall with `pip install -e .`")


def check_eval_configs(configs: Sequence[Mapping]) -> None:
    for c in configs:
        name = c.get("name", "?")
        if c.get("scorer") == "math_verify" and c.get("system_prompt") != prompts.SYSTEM_PROMPT:
            raise ValueError(f"eval {name}: system_prompt must equal prompts.SYSTEM_PROMPT")
        for key in _CONFIG_OWNED_KEYS:
            if key in c:
                raise ValueError(f"eval {name}: {key} comes from configs/base.yaml; remove it from the eval YAML")


def check_eval_revisions(cfg: Mapping, configs: Sequence[Mapping]) -> None:
    """Every eval dataset must have a pinned revision in configs/base.yaml (data.<key>.path / .revision)."""
    pinned = dataset_revisions(cfg)
    unpinned = sorted({c["dataset"] for c in configs} - set(pinned))
    if unpinned:
        raise ValueError(f"eval datasets without a pinned revision in configs/base.yaml `data`: {unpinned}")


def load_eval_configs(cfg: Mapping, with_code: bool = False) -> list[dict]:
    from eval_anything import load_eval_configs as _load

    configs = list(_load(str(resolve_path(cfg["eval"]["config"]))))
    if with_code:
        configs += list(_load(str(resolve_path(cfg["eval"]["code_config"]))))
    check_eval_configs(configs)
    check_eval_revisions(cfg, configs)
    return configs


@contextmanager
def pinned_eval_datasets(revisions: Mapping[str, str]) -> Iterator[Counter]:
    """While active, eval-anything loads every pinned dataset at its pinned Hub revision.

    eval-anything 0.2 has no revision setting: GenericEval.load_data calls the ``load_dataset`` that
    eval_anything.evals.generic imported, without a revision. This temporarily swaps that module attribute for
    a wrapper that adds ``revision=<pinned commit>`` for every pinned dataset path, and restores it on exit.
    Yields a Counter of calls per dataset path, so the caller can check that every eval dataset was loaded
    through the wrapper (which catches a future eval-anything that loads data some other way).
    """
    from eval_anything.evals import generic

    original = generic.load_dataset
    calls: Counter = Counter()

    def load_dataset_pinned(path, *args, **kwargs):
        if path in revisions:
            requested = kwargs.get("revision")
            if requested not in (None, revisions[path]):
                raise ValueError(f"{path}: revision {requested!r} conflicts with the pinned {revisions[path]!r}")
            kwargs["revision"] = revisions[path]
            calls[path] += 1
        return original(path, *args, **kwargs)

    generic.load_dataset = load_dataset_pinned
    try:
        yield calls
    finally:
        generic.load_dataset = original


def ensure_code_sandbox(mode: str | None) -> str:
    """Enable a sandbox for model-generated code, or raise SandboxError. Never runs code unsandboxed.

    mode None means bubblewrap if it is installed and passes eval-anything's probe. eval-anything's own
    "auto" mode would fall back to unsandboxed execution, so it is never used.
    """
    from eval_anything.rewards import code_execution

    posix = _std_platform.system() != "Windows"
    if mode is None:
        if not (posix and shutil.which("bwrap")):
            raise SandboxError("code evals need a sandbox: pass --sandbox docker, or install bubblewrap (bwrap)")
        mode = "bwrap"
    if mode == "bwrap":
        if not (posix and shutil.which("bwrap")):
            raise SandboxError("--sandbox bwrap: bubblewrap is not installed")
        probe = getattr(code_execution, "_probe_bwrap", None)
        if probe is None:
            raise SandboxError("this eval-anything has no bwrap probe; use --sandbox docker")
        ok, detail = probe()
        if not ok:
            raise SandboxError(f"bubblewrap cannot sandbox code here ({detail}); use --sandbox docker")
    elif mode == "docker":
        if shutil.which("docker") is None:
            raise SandboxError("--sandbox docker: docker is not installed")
        cmd = ["docker", "run", "--rm", "--network=none", _DOCKER_IMAGE, "python", "-c", "pass"]
        probe = subprocess.run(cmd, capture_output=True, timeout=900)
        if probe.returncode != 0:
            detail = probe.stderr.decode(errors="replace")[:300]
            raise SandboxError(f"docker sandbox probe failed: {detail}")
    else:
        raise SandboxError(f"sandbox {mode!r} is not allowed; use docker or bwrap")
    code_execution.set_sandbox_mode(mode)
    logger.info("code evals will run in the %s sandbox", mode)
    return mode


def summarize_eval(results: Mapping, examples: Mapping | None = None) -> dict:
    """Per eval: metric, score, n, standard error over prompts, truncation rate, throughput."""
    out = {}
    for name, r in results.items():
        timing = r.get("timing") or {}
        entry = {
            "metric": r.get("metric"),
            "score": r.get("score"),
            "n": r.get("n"),
            "samples_per_prompt": r.get("samples_per_prompt", 1),
            "errored": r.get("errored"),
            "failure_types": r.get("failure_types"),
            "generated_tokens": timing.get("generated_tokens"),
            "generation_seconds": timing.get("generation_seconds"),
            "tokens_per_second": timing.get("tokens_per_second"),
        }
        exs = (examples or {}).get(name) or []
        if exs:
            scores = [float(e.get("score") or 0.0) for e in exs]
            n = len(scores)
            if n > 1:
                mean = sum(scores) / n
                var = sum((s - mean) ** 2 for s in scores) / (n - 1)
                entry["stderr"] = math.sqrt(var / n)
            samples = [s for e in exs for s in (e.get("samples") or []) if s.get("truncated") is not None]
            # Truncation is tracked, not penalised (README, "Decisions"): truncated_correct_rate is how much
            # the score would drop if truncated completions scored 0.
            entry["truncation_rate"] = (sum(bool(s["truncated"]) for s in samples) / len(samples)) if samples else None
            entry["truncated_correct_rate"] = (
                sum(bool(s["truncated"]) and float(s.get("score") or 0.0) >= 1.0 for s in samples) / len(samples)
                if samples else None
            )
        out[name] = entry
    return out


def eval_checkpoint(
    cfg: Mapping,
    adapter_path: str | os.PathLike | None = None,
    *,
    llm=None,
    eval_configs: Sequence[Mapping] | None = None,
    output_dir: str | os.PathLike | None = None,
    limit: int | None = None,
) -> dict:
    """Evaluate the base model (adapter_path=None) or a LoRA checkpoint with eval-anything.

    Sampling comes from cfg: temperature, top_p, seed, max_new_tokens, samples_per_prompt (mean@k),
    batch_size and thinking OFF. Eval datasets load at their pinned revisions (pinned_eval_datasets).
    Returns {"results", "results_path", "summary", "wall_seconds", "dataset_revisions"}.
    """
    import eval_anything

    _require_eval_anything()
    configs = load_eval_configs(cfg) if eval_configs is None else [dict(c) for c in eval_configs]
    check_eval_configs(configs)
    check_eval_revisions(cfg, configs)
    if adapter_path is not None and not os.path.isdir(adapter_path):
        raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_path}")
    if llm is None:
        llm = rollout.make_llm(cfg, enable_lora=adapter_path is not None)

    out_dir = Path(output_dir) if output_dir is not None else None
    before: set[Path] = set()
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("quick_eval_*.json"))

    revisions = dataset_revisions(cfg)
    sampling = cfg["sampling"]
    start = time.perf_counter()
    with pinned_eval_datasets(revisions) as calls:
        results = eval_anything.quick_eval(
            llm,
            eval_configs=configs,
            limit=limit,
            batch_size=cfg["eval"]["batch_size"],
            max_new_tokens=sampling["max_new_tokens"],
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            seed=sampling["seed"],
            think=bool(cfg["model"]["enable_thinking"]),
            samples_per_prompt=cfg["eval"]["samples_per_prompt"],
            output_dir=str(out_dir) if out_dir is not None else None,
            lora_path=str(adapter_path) if adapter_path is not None else None,
        )
    wall = time.perf_counter() - start
    bypassed = sorted({c["dataset"] for c in configs} - set(calls))
    if bypassed:
        raise RuntimeError(f"eval-anything loaded {bypassed} without the pinned revision (did its data loading "
                           "change?); the eval results cannot be trusted to use the pinned datasets")

    results_path, examples = None, None
    if out_dir is not None:
        new_files = sorted(set(out_dir.glob("quick_eval_*.json")) - before, key=lambda p: p.stat().st_mtime)
        if new_files:
            results_path = new_files[-1]
            examples = json.loads(results_path.read_text(encoding="utf-8")).get("examples")
    return {
        "results": results,
        "results_path": str(results_path) if results_path is not None else None,
        "summary": summarize_eval(results, examples),
        "wall_seconds": wall,
        "dataset_revisions": {c["dataset"]: revisions[c["dataset"]] for c in configs},
    }
