"""Accelerator detection.

PyTorch on ROCm reuses ``torch.cuda`` and the ``"cuda"`` device string, so every code path is the same on
NVIDIA and AMD. This module only tells them apart (via ``torch.version.hip``) for logs and run metadata.
"""

from __future__ import annotations

import platform as _std_platform
import sys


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
        "python": sys.version.split()[0],
        "os": _std_platform.platform(),
    }
