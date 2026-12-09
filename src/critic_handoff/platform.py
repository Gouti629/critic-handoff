"""Accelerator detection.

PyTorch on ROCm reuses ``torch.cuda`` and the ``"cuda"`` device string, so every code path is the same on
NVIDIA and AMD. This module only tells them apart (via ``torch.version.hip``) for logs and run metadata.

platform_info() initializes CUDA/HIP in the calling process (the GPU name). A training process must not do that
before vLLM starts its engine; platform_info_isolated() reads the same in a child process instead.
"""

from __future__ import annotations

import json
import logging
import os
import platform as _std_platform
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def backend() -> str:
    """'cuda' (NVIDIA), 'rocm' (AMD) or 'cpu'."""
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    return "rocm" if getattr(torch.version, "hip", None) else "cuda"


def device() -> str:
    """Torch device string. 'cuda' on both NVIDIA and AMD."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def gpu_name(index: int = 0) -> str | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(index)


def driver_version() -> str | None:
    """The GPU driver: nvidia-smi's driver_version (CUDA), else the amdgpu kernel module's version (ROCm); None when
    neither is there. A child process, so it never initializes CUDA here."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=60, check=True).stdout.split()
            if out:
                return out[0]
        except (OSError, subprocess.SubprocessError):
            pass
    amdgpu = Path("/sys/module/amdgpu/version")
    try:
        return amdgpu.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def platform_info() -> dict:
    import torch

    available = torch.cuda.is_available()
    return {
        "backend": backend(),
        "device": device(),
        "gpu_name": gpu_name(),
        "gpu_count": torch.cuda.device_count() if available else 0,
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "hip_version": getattr(torch.version, "hip", None),
        "driver": driver_version() if available else None,
        "python": sys.version.split()[0],
        "os": _std_platform.platform(),
    }


_ISOLATED: dict | None = None
_CHILD = "import json; from critic_handoff.platform import platform_info; print(json.dumps(platform_info()))"


def platform_info_isolated() -> dict:
    """platform_info() without initializing CUDA/HIP in this process: from a child Python process, unless this
    process has initialized it already. Cached for the process (its GPU does not change). On failure, a record with
    the error and no GPU fields."""
    global _ISOLATED
    import torch

    if torch.cuda.is_initialized():
        return platform_info()
    if _ISOLATED is None:
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[1])  # importable in the child without an installed package
        env["PYTHONPATH"] = os.pathsep.join([src, *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
        try:
            out = subprocess.run([sys.executable, "-c", _CHILD], capture_output=True, text=True, timeout=600,
                                 check=True, env=env).stdout
            _ISOLATED = json.loads(out.strip().splitlines()[-1])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            logger.warning("could not read the platform in a child process: %s", exc)
            return {"backend": None, "gpu_name": None, "error": f"{type(exc).__name__}: {exc}"[:500]}
    return dict(_ISOLATED)
