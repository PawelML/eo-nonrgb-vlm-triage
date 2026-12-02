# Copied from basal-omni-inference-opt (same author, Apache-2.0) at commit e292235:
# src/basal_opt/kernels/resample_weights.py. Only import paths changed.
"""Fixed-point weights of PyTorch's uint8 antialiased bicubic resize, reproduced exactly.

The pinned Gemma 4 image processor resizes `uint8` CHW tensors with torchvision's bicubic resize
(`antialias=True`). On the CPU, PyTorch computes that in separable passes (horizontal first, then
vertical) with int16 fixed-point weights, rounding and clamping to `uint8` after each pass. These
weights let a GPU kernel reproduce the processor's output bit for bit. B2 verified the scheme
against torchvision on every image size of the frozen v2 benchmark before the kernel was written.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

CUBIC_A = -0.5  # the bicubic coefficient PyTorch's antialiased path uses


def cubic(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    x = np.abs(x)
    a = CUBIC_A
    near = ((a + 2) * x - (a + 3)) * x * x + 1
    far = (((x - 5) * x + 8) * x - 4) * a
    return np.where(x < 1, near, np.where(x < 2, far, 0.0))


@dataclass(frozen=True)
class AxisWeights:
    """One axis: first source index and fixed-point weights per output index."""

    start: npt.NDArray[np.int32]  # [out]
    weights: npt.NDArray[np.int32]  # [out, taps], zero beyond each output's support
    precision: int  # weights are scaled by 2**precision

    @property
    def taps(self) -> int:
        return int(self.weights.shape[1])


def bicubic_aa_weights(in_size: int, out_size: int) -> AxisWeights:
    if in_size <= 0 or out_size <= 0:
        raise ValueError("sizes must be positive")
    scale = in_size / out_size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    inv_scale = 1.0 / scale if scale >= 1.0 else 1.0
    centers = scale * (np.arange(out_size) + 0.5)
    # C `(int64_t)` casts truncate toward zero, not down; np.trunc keeps that for negative values.
    starts = np.maximum(np.trunc(centers - support + 0.5).astype(np.int64), 0)
    stops = np.minimum(np.trunc(centers + support + 0.5).astype(np.int64), in_size)
    taps = int((stops - starts).max())
    index = np.arange(taps)
    valid = index[None, :] < (stops - starts)[:, None]
    offsets = (index[None, :] + starts[:, None] - centers[:, None] + 0.5) * inv_scale
    weights = np.where(valid, cubic(offsets), 0.0)
    weights /= weights.sum(axis=1, keepdims=True)
    largest = float(weights.max())
    precision = 0
    while precision < 22 and int(0.5 + largest * (1 << (precision + 1))) < (1 << 15):
        precision += 1
    scaled = weights * (1 << precision)
    fixed = np.where(scaled >= 0, np.trunc(0.5 + scaled), np.trunc(-0.5 + scaled))
    return AxisWeights(starts.astype(np.int32), fixed.astype(np.int32), precision)


def resample_axis(image: npt.NDArray[np.uint8], axis: int, out_size: int) -> npt.NDArray[np.uint8]:
    """Slow NumPy reference of one uint8 pass (HWC image, axis 0 = rows, 1 = columns)."""
    axis_weights = bicubic_aa_weights(image.shape[axis], out_size)
    source = np.moveaxis(image.astype(np.int64), axis, 0)
    out = np.empty((out_size, *source.shape[1:]), dtype=np.int64)
    bias = 1 << (axis_weights.precision - 1)
    for i, (start, row) in enumerate(zip(axis_weights.start, axis_weights.weights, strict=True)):
        acc = np.full(source.shape[1:], bias, dtype=np.int64)
        for k, weight in enumerate(row):
            if weight:
                acc += source[start + k] * int(weight)
        out[i] = np.clip(acc >> axis_weights.precision, 0, 255)
    return np.moveaxis(out, 0, axis).astype(np.uint8)


def resize_uint8(image: npt.NDArray[np.uint8], height: int, width: int) -> npt.NDArray[np.uint8]:
    """Reference HWC uint8 resize: horizontal pass first; an unchanged axis is skipped."""
    if image.shape[1] != width:
        image = resample_axis(image, 1, width)
    if image.shape[0] != height:
        image = resample_axis(image, 0, height)
    return image


def target_size(
    height: int, width: int, patch_size: int = 16, max_patches: int = 2520, pooling: int = 3
) -> tuple[int, int]:
    """Gemma 4's aspect-preserving target size (`get_aspect_ratio_preserving_size`, 5.17).

    Raises for images too thin to fit, where the processor has special cases this port does not
    reproduce.
    """
    factor = math.sqrt(max_patches * patch_size**2 / (height * width))
    side = pooling * patch_size
    target_h = math.floor(factor * height / side) * side
    target_w = math.floor(factor * width / side) * side
    if target_h == 0 or target_w == 0:
        raise ValueError(f"{width}x{height} is too thin for the fused image path")
    return target_h, target_w
