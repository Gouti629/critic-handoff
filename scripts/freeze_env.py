#!/usr/bin/env python
"""Write a pip constraints file with the exact versions of this environment's key packages.

  python scripts/freeze_env.py constraints/rocm-phaseB.txt [--note "ROCm 6.4, MI300X pilot"]
  pip install -e . -c constraints/rocm-phaseB.txt

The packages are runmeta.CONSTRAINED: torch, vllm, transformers, peft, datasets, pyarrow, numpy, math-verify and
huggingface_hub, the subset of constraints/cuda-phaseA.txt. eval-anything stays pinned by commit in pyproject.toml.
A version is written exactly as installed (a local label such as +rocm6.4 included); a package that is not installed
is written as a comment, so the file says what was missing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from critic_handoff import runmeta
from critic_handoff.platform import platform_info_isolated


def render(versions: dict, platform: dict, note: str | None = None) -> str:
    lines = [f"# Written by scripts/freeze_env.py at {runmeta.now_iso()} (Python {sys.version.split()[0]}; "
             f"{platform.get('backend')} {platform.get('gpu_name') or ''}; CUDA {platform.get('cuda_version')}, "
             f"HIP {platform.get('hip_version')}, driver {platform.get('driver')})".rstrip()]
    if note:
        lines.append(f"# {note}")
    lines.append("#   pip install -e . -c <this file>   (eval-anything stays pinned by commit in pyproject.toml)")
    for name in runmeta.CONSTRAINED:
        version = versions.get(name)
        lines.append(f"{name}=={version}" if version else f"# {name}: not installed")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts/freeze_env.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", help="constraints file to write, e.g. constraints/rocm-phaseB.txt")
    parser.add_argument("--note", default=None, help="a comment line, e.g. the image or machine")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(runmeta.package_versions(runmeta.CONSTRAINED), platform_info_isolated(), args.note),
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
