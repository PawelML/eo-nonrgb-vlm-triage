"""Guards that stop platform flags from being claimed on the wrong hardware."""

from __future__ import annotations

import platform as _platform
import re

PLATFORMS: frozenset[str] = frozenset(
    {"rtx3090_server", "jetson_edge_verified", "colab_a100_sm80", "colab_l4_sm89", "cpu_only"}
)

_L4_TOKEN = re.compile(r"\bL4\b", re.IGNORECASE)


def check_platform(name: str, *, machine: str, gpu_name: str | None) -> None:
    """Raise if ``name`` is not justified by the machine architecture and GPU name.

    ``cpu_only`` never raises. An unknown ``name`` raises ``ValueError``. A mismatch raises
    ``RuntimeError``.
    """
    if name not in PLATFORMS:
        raise ValueError(f"unknown platform {name!r}; expected one of {sorted(PLATFORMS)}")
    arch = machine.lower()
    gpu = gpu_name.lower() if gpu_name is not None else None

    if name == "jetson_edge_verified":
        if arch not in {"aarch64", "arm64"}:
            raise RuntimeError(f"jetson_edge_verified requires an ARM64 machine, got {machine!r}")
        if gpu is None or "orin" not in gpu:
            raise RuntimeError(f"jetson_edge_verified requires an Orin GPU, got {gpu_name!r}")
    elif name == "rtx3090_server":
        if arch not in {"x86_64", "amd64"}:
            raise RuntimeError(f"rtx3090_server requires an x86_64 machine, got {machine!r}")
        if gpu is None or "3090" not in gpu:
            raise RuntimeError(f"rtx3090_server requires an RTX 3090 GPU, got {gpu_name!r}")
    elif name == "colab_a100_sm80":
        if gpu is None or "a100" not in gpu:
            raise RuntimeError(f"colab_a100_sm80 requires an A100 GPU, got {gpu_name!r}")
    elif name == "colab_l4_sm89":
        if gpu_name is None or _L4_TOKEN.search(gpu_name) is None:
            raise RuntimeError(f"colab_l4_sm89 requires an L4 GPU, got {gpu_name!r}")


def _current_gpu_name() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    name: str = torch.cuda.get_device_name(0)
    return name


def require_platform(name: str) -> None:
    """Check ``name`` against this machine's architecture and CUDA device name (if any)."""
    check_platform(name, machine=_platform.machine(), gpu_name=_current_gpu_name())
