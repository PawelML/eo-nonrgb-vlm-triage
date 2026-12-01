from __future__ import annotations

import pytest

from eo_triage.platform import PLATFORMS, check_platform, require_platform


def test_jetson_rejected_off_arm64() -> None:
    with pytest.raises(RuntimeError):
        check_platform("jetson_edge_verified", machine="x86_64", gpu_name="Orin (nvgpu)")


def test_jetson_rejected_on_arm64_without_orin_gpu() -> None:
    with pytest.raises(RuntimeError):
        check_platform(
            "jetson_edge_verified", machine="aarch64", gpu_name="NVIDIA GeForce RTX 3090"
        )
    with pytest.raises(RuntimeError):
        check_platform("jetson_edge_verified", machine="aarch64", gpu_name=None)


def test_jetson_accepted_on_arm64_orin() -> None:
    check_platform("jetson_edge_verified", machine="aarch64", gpu_name="Orin (nvgpu)")


def test_rtx3090_rejected_on_arm64() -> None:
    with pytest.raises(RuntimeError):
        check_platform("rtx3090_server", machine="aarch64", gpu_name="NVIDIA GeForce RTX 3090")


def test_rtx3090_rejected_on_wrong_gpu_or_missing_gpu() -> None:
    with pytest.raises(RuntimeError):
        check_platform("rtx3090_server", machine="x86_64", gpu_name="NVIDIA A100-SXM4-40GB")
    with pytest.raises(RuntimeError):
        check_platform("rtx3090_server", machine="x86_64", gpu_name=None)


def test_rtx3090_accepted_on_x86_with_3090() -> None:
    check_platform("rtx3090_server", machine="x86_64", gpu_name="NVIDIA GeForce RTX 3090")


def test_colab_l4_accepts_l4_and_rejects_l40s() -> None:
    check_platform("colab_l4_sm89", machine="x86_64", gpu_name="NVIDIA L4")
    with pytest.raises(RuntimeError):
        check_platform("colab_l4_sm89", machine="x86_64", gpu_name="NVIDIA L40S")
    with pytest.raises(RuntimeError):
        check_platform("colab_l4_sm89", machine="x86_64", gpu_name=None)


def test_colab_a100_requires_a100() -> None:
    check_platform("colab_a100_sm80", machine="x86_64", gpu_name="NVIDIA A100-SXM4-40GB")
    with pytest.raises(RuntimeError):
        check_platform("colab_a100_sm80", machine="x86_64", gpu_name="NVIDIA L4")


def test_unknown_platform_raises_value_error() -> None:
    with pytest.raises(ValueError):
        check_platform("rtx4090_server", machine="x86_64", gpu_name="NVIDIA GeForce RTX 4090")


def test_cpu_only_never_raises() -> None:
    check_platform("cpu_only", machine="aarch64", gpu_name=None)
    check_platform("cpu_only", machine="x86_64", gpu_name="NVIDIA GeForce RTX 3090")
    assert "cpu_only" in PLATFORMS


def test_require_platform_cpu_only_runs_on_this_machine() -> None:
    require_platform("cpu_only")
    with pytest.raises(ValueError):
        require_platform("not_a_platform")
