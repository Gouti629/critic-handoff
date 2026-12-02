"""Run provenance: run_meta.json (one entry per stage) and timing.json in a run directory.

Each stage entry records the git commit, resolved config and overrides, platform (CUDA/ROCm, GPU),
package versions, PROMPT_VERSION and the grader identity. scripts/promote_phase0.py compares the last two
against the current code before promoting anything into data/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from critic_handoff import grading, prompts
from critic_handoff.config import repo_root

RUN_META = "run_meta.json"
TIMING = "timing.json"
PACKAGES = (
    "critic-handoff", "torch", "transformers", "vllm", "peft", "datasets", "pyarrow", "numpy",
    "eval-anything", "math-verify", "huggingface_hub", "lm_eval",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_info(root: Path | None = None) -> dict:
    root = root or repo_root()

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30, check=True
        ).stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "branch": None}
    try:
        dirty = bool(run("status", "--porcelain"))
        branch = run("rev-parse", "--abbrev-ref", "HEAD")
    except (OSError, subprocess.SubprocessError):
        dirty, branch = None, None
    return {"commit": commit, "dirty": dirty, "branch": branch}


def _vcs_commit(dist_name: str) -> str | None:
    try:
        text = metadata.distribution(dist_name).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not text:
        return None
    try:
        return json.loads(text).get("vcs_info", {}).get("commit_id")
    except ValueError:
        return None


def package_versions(names: Iterable[str] = PACKAGES) -> dict:
    out: dict = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    out["eval-anything_commit"] = _vcs_commit("eval-anything")
    return out


def collect(
    cfg: Mapping,
    *,
    stage: str,
    config_path: str | os.PathLike | None = None,
    overrides: Iterable[str] = (),
    with_platform: bool = True,
) -> dict:
    """Provenance for one stage.

    with_platform=False skips platform_info(): reading the GPU name initializes CUDA/HIP, which should not
    happen in the parent process before vLLM starts its engine. Callers then add it when the stage ends.
    """
    meta = {
        "stage": stage,
        "started_at": now_iso(),
        "argv": list(sys.argv),
        "git": git_info(),
        "config_path": str(config_path) if config_path is not None else None,
        "overrides": list(overrides),
        "config": dict(cfg),
        "platform": None,
        "packages": package_versions(),
        "prompt_version": prompts.PROMPT_VERSION,
        "prompt_fingerprint": prompts.prompt_fingerprint(),
        "grader": grading.grader_info(),
        "grader_id": grading.grader_id(),
    }
    if with_platform:
        from critic_handoff.platform import platform_info

        meta["platform"] = platform_info()
    return meta


def atomic_write_json(path: str | os.PathLike, obj: object) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path: str | os.PathLike, default: object = None) -> object:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_stage_meta(run_dir: str | os.PathLike, meta: Mapping) -> Path:
    """Insert or replace this stage's entry in <run_dir>/run_meta.json."""
    path = Path(run_dir) / RUN_META
    data = read_json(path, default={}) or {}
    data.setdefault("stages", {})[meta["stage"]] = dict(meta)
    return atomic_write_json(path, data)


def read_run_meta(run_dir: str | os.PathLike) -> dict:
    return read_json(Path(run_dir) / RUN_META, default={}) or {}


def update_timing(run_dir: str | os.PathLike, stage: str, entry: Mapping) -> Path:
    path = Path(run_dir) / TIMING
    data = read_json(path, default={}) or {}
    data[stage] = dict(entry)
    return atomic_write_json(path, data)
