"""Config loading: YAML files with single inheritance plus ``key=value`` command-line overrides.

A file may name its parent with a top-level ``base: <path>`` key, resolved relative to that file. The child
is deep-merged over the parent: mappings merge key by key, lists and scalars replace the parent's value.

Overrides look like ``sampling.seed=1`` or ``run_dir=runs/smoke``. Values are parsed as YAML, so numbers,
booleans, ``null`` and ``[a, b]`` get their natural types. The key must already exist in the merged config,
so a typo fails loudly instead of being silently ignored.

Relative paths inside configs (run_dir, eval.config, ...) are resolved against the repository root by
``resolve_path``, so scripts behave the same from any working directory.

``python -m critic_handoff.config [CONFIG] [key=value ...] [--get dotted.key]`` prints the resolved config,
or a single value (shell scripts use this, e.g. scripts/ifeval_step0.sh).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = "configs/phase0.yaml"

_SRC_LAYOUT_ROOT = Path(__file__).resolve().parents[2]
_MISSING = object()
# PyYAML follows YAML 1.1 and reads "1e-4" (no dot) as a string; overrides should get a float.
_SCI_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class ConfigError(ValueError):
    """A config file or override is invalid."""


def repo_root() -> Path:
    """Repository root for the editable (src-layout) install; the working directory otherwise."""
    if (_SRC_LAYOUT_ROOT / "pyproject.toml").is_file() and (_SRC_LAYOUT_ROOT / "configs").is_dir():
        return _SRC_LAYOUT_ROOT
    return Path.cwd()


def resolve_path(path: str | Path) -> Path:
    """Absolute paths pass through; relative ones are taken relative to the repository root."""
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


def deep_merge(base: Mapping, override: Mapping) -> dict:
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level of a config must be a mapping")
    return data


def load_yaml(path: str | Path, _chain: tuple[Path, ...] = ()) -> dict:
    """Load one config file and, recursively, the parents named by its ``base:`` key."""
    path = resolve_path(path).resolve()
    if path in _chain:
        cycle = " -> ".join(str(p) for p in (*_chain, path))
        raise ConfigError(f"config inheritance cycle: {cycle}")
    data = _read_yaml(path)
    parent = data.pop("base", None)
    if parent is None:
        return data
    if not isinstance(parent, str):
        raise ConfigError(f"{path}: `base` must be a path string, got {parent!r}")
    return deep_merge(load_yaml(path.parent / parent, (*_chain, path)), data)


def parse_value(raw: str) -> Any:
    raw = raw.strip()
    if raw == "":
        return ""
    value = yaml.safe_load(raw)
    if isinstance(value, str) and _SCI_FLOAT_RE.match(value):
        return float(value)
    return value


def apply_overrides(cfg: Mapping, overrides: Iterable[str]) -> dict:
    out = copy.deepcopy(dict(cfg))
    for item in overrides:
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ConfigError(f"override must look like dotted.key=value, got {item!r}")
        parts = key.split(".")
        node: Any = out
        for depth, part in enumerate(parts):
            if not isinstance(node, dict) or part not in node:
                where = ".".join(parts[:depth]) or "the top level"
                known = sorted(node) if isinstance(node, dict) else []
                raise ConfigError(f"unknown config key {key!r}: no {part!r} under {where} (known: {known})")
            if depth == len(parts) - 1:
                node[part] = parse_value(raw)
            else:
                node = node[part]
    return out


def pinned_entries(cfg: Mapping) -> dict[str, Mapping]:
    """Config entries that name a Hub repo and must be pinned: ``model`` and every ``data.<key>`` with a path."""
    out: dict[str, Mapping] = {}
    if isinstance(cfg.get("model"), Mapping):
        out["model"] = cfg["model"]
    for key, entry in (cfg.get("data") or {}).items():
        if isinstance(entry, Mapping) and "path" in entry:
            out[f"data.{key}"] = entry
    return out


def revisions(cfg: Mapping) -> dict[str, str | None]:
    """{"model": sha, "data.gsm8k": sha, ...}: what a run was made with (recorded and compared by promote)."""
    return {where: entry.get("revision") for where, entry in pinned_entries(cfg).items()}


def dataset_revisions(cfg: Mapping) -> dict[str, str]:
    """Hub dataset path -> pinned commit, e.g. {"openai/gsm8k": "740312ad..."}."""
    return {e["path"]: e["revision"] for where, e in pinned_entries(cfg).items() if where.startswith("data.")}


def validate(cfg: Mapping) -> None:
    """Cross-checks between the config and code-level invariants."""
    from critic_handoff import prompts

    model = cfg.get("model") or {}
    if "enable_thinking" in model and bool(model["enable_thinking"]) != prompts.ENABLE_THINKING:
        raise ConfigError(
            f"model.enable_thinking={model['enable_thinking']!r} but prompts.py renders every prompt with "
            f"enable_thinking={prompts.ENABLE_THINKING}. Changing it means new prompts: edit prompts.py and bump "
            f"PROMPT_VERSION instead of overriding the config."
        )
    for where, entry in pinned_entries(cfg).items():
        revision = entry.get("revision")
        if not (isinstance(revision, str) and _COMMIT_RE.match(revision)):
            raise ConfigError(
                f"{where}.revision must be a full 40-character Hub commit hash, got {revision!r}. Example IDs are "
                "row indices, so they only identify the same question at a fixed commit; null or a branch name "
                "can change under you."
            )


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: Iterable[str] = ()) -> dict:
    cfg = apply_overrides(load_yaml(path), list(overrides))
    validate(cfg)
    return cfg


def get(cfg: Mapping, dotted: str, default: Any = _MISSING) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif default is not _MISSING:
            return default
        else:
            raise KeyError(dotted)
    return node


def derive_seed(base_seed: int, *parts: object) -> int:
    """Deterministic 31-bit seed for one random stream, e.g. ``derive_seed(0, "filter", "order")``.

    Streams are independent of each other and of processing order, so resuming a run or changing batch
    sizes does not change which prompts are drawn or how a given prompt is sampled.
    """
    key = "/".join(str(p) for p in (base_seed, *parts))
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2)
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m critic_handoff.config", description="Print a resolved config, or one value of it."
    )
    parser.add_argument("items", nargs="*", help=f"[CONFIG] [key=value ...]; CONFIG defaults to {DEFAULT_CONFIG}")
    parser.add_argument("--get", dest="key", help="dotted key to print, e.g. sampling.temperature")
    args = parser.parse_args(argv)
    paths = [x for x in args.items if "=" not in x]
    overrides = [x for x in args.items if "=" in x]
    if len(paths) > 1:
        parser.error(f"expected at most one config path, got {paths}")
    cfg = load_config(paths[0] if paths else DEFAULT_CONFIG, overrides)
    if args.key is None:
        print(yaml.safe_dump(cfg, sort_keys=False).rstrip())
    else:
        print(_format_value(get(cfg, args.key)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
