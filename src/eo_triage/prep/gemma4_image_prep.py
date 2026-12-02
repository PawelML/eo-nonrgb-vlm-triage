# Copied from basal-omni-inference-opt (same author, Apache-2.0) at commit e292235:
# src/basal_opt/kernels/gemma4_image_prep.py. Only import paths and one typing line changed.
"""Fused OpenAI Triton image preparation for the Gemma 4 vision tower (B2 work item 3).

Reproduces the pinned processor contract (transformers 5.17 `Gemma4ImageProcessor`, 280 soft
tokens): aspect-preserving antialiased bicubic resize of `uint8` RGB, rescale by 1/255 with no
mean/std, 16-pixel patches in (row, column, channel) order, zero padding to 2520 patches, and
(x, y) patch position IDs padded with -1.

Compact `uint8` images go to the GPU in one pinned copy. Two kernels then produce the model input.
The resize is separable, and PyTorch rounds to `uint8` between its horizontal and vertical passes,
so an exact port needs that intermediate:

1. `_horizontal`: the horizontal pass, `uint8` to a `uint8` intermediate.
2. `_vertical_patches`: the vertical pass fused with rescale, patch layout, padding, cast to the
   output dtype and position IDs. It writes every byte of `pixel_values` exactly once.

Both passes use PyTorch's int16 fixed-point weights (`resample_weights`), so the `uint8` resize is
bit-identical to the processor. The float32 output then equals the processor's `pixel_values`, and
the BF16 output equals what the server feeds the model after its own BF16 cast.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import triton
import triton.language as tl

from eo_triage.prep.resample_weights import AxisWeights, bicubic_aa_weights, target_size

PATCH = 16
MAX_PATCHES = 2520  # 280 soft tokens x 3 x 3 pooling
PATCH_VALUES = PATCH * PATCH * 3
RESCALE = 0.00392156862745098  # processor_config.json rescale_factor (1/255)
META = 12  # int32 fields per image, see `_pack`
HORIZONTAL_BLOCK = 512


@triton.jit  # type: ignore[untyped-decorator]
def _horizontal(  # type: ignore[no-untyped-def]
    src_ptr, mid_ptr, table_ptr, meta_ptr, TAPS: tl.constexpr, BLOCK: tl.constexpr
):
    b = tl.program_id(0)
    row = tl.program_id(1)
    block = tl.program_id(2)
    meta = meta_ptr + b * 12
    h_in = tl.load(meta + 0)
    w_in = tl.load(meta + 1)
    w_out = tl.load(meta + 3)
    src = tl.load(meta + 4)
    mid = tl.load(meta + 5)
    table = tl.load(meta + 6)
    precision = tl.load(meta + 8)
    index = block * BLOCK + tl.arange(0, BLOCK)
    valid = (row < h_in) & (index < 3 * w_out)
    x = index // 3
    channel = index % 3
    row_table = table + x * (TAPS + 1)
    start = tl.load(table_ptr + row_table, mask=valid, other=0)
    acc = tl.zeros([BLOCK], dtype=tl.int32) + (1 << (precision - 1))
    for k in tl.static_range(TAPS):
        weight = tl.load(table_ptr + row_table + 1 + k, mask=valid, other=0)
        column = start + k
        pixel = tl.load(
            src_ptr + src + (row * w_in + column) * 3 + channel,
            mask=valid & (column < w_in),
            other=0,
        )
        acc += weight * pixel.to(tl.int32)
    value = tl.minimum(tl.maximum(acc >> precision, 0), 255)
    tl.store(mid_ptr + mid + row * 3 * w_out + index, value.to(tl.uint8), mask=valid)


@triton.jit  # type: ignore[untyped-decorator]
def _vertical_patches(  # type: ignore[no-untyped-def]
    mid_ptr,
    out_ptr,
    position_ptr,
    table_ptr,
    meta_ptr,
    scale,
    TAPS: tl.constexpr,
    MAX_PATCHES: tl.constexpr,
):
    b = tl.program_id(0)
    patch = tl.program_id(1)
    meta = meta_ptr + b * 12
    h_in = tl.load(meta + 0)
    h_out = tl.load(meta + 2)
    w_out = tl.load(meta + 3)
    mid = tl.load(meta + 5)
    table = tl.load(meta + 7)
    precision = tl.load(meta + 9)
    columns = w_out // 16
    real = patch < columns * (h_out // 16)
    py = patch // columns
    px = patch % columns
    element = tl.arange(0, 1024)  # 16 x 16 x 3 = 768 values, padded to a power of two
    inside = element < 768
    y = py * 16 + element // 48
    x = px * 16 + (element // 3) % 16
    channel = element % 3
    valid = inside & real
    row_table = table + y * (TAPS + 1)
    start = tl.load(table_ptr + row_table, mask=valid, other=0)
    acc = tl.zeros([1024], dtype=tl.int32) + (1 << (precision - 1))
    for k in tl.static_range(TAPS):
        weight = tl.load(table_ptr + row_table + 1 + k, mask=valid, other=0)
        source_row = start + k
        pixel = tl.load(
            mid_ptr + mid + (source_row * w_out + x) * 3 + channel,
            mask=valid & (source_row < h_in),
            other=0,
        )
        acc += weight * pixel.to(tl.int32)
    byte = tl.minimum(tl.maximum(acc >> precision, 0), 255)
    value = tl.where(valid, byte.to(tl.float32) * scale, 0.0)
    flat = b * MAX_PATCHES + patch
    tl.store(out_ptr + flat * 768 + element, value.to(out_ptr.dtype.element_ty), mask=inside)
    pair = tl.arange(0, 2)
    position = tl.where(real, tl.where(pair == 0, px, py), -1)
    tl.store(position_ptr + flat * 2 + pair, position.to(tl.int64))


@lru_cache(maxsize=256)
def _weights(in_size: int, out_size: int) -> AxisWeights:
    return bicubic_aa_weights(in_size, out_size)


def _rows(axis: AxisWeights, taps: int) -> npt.NDArray[np.int32]:
    rows = np.zeros((axis.start.shape[0], taps + 1), dtype=np.int32)
    rows[:, 0] = axis.start
    rows[:, 1 : 1 + axis.taps] = axis.weights
    return rows


@dataclass(frozen=True)
class Prepared:
    pixel_values: torch.Tensor  # [B, 2520, 768], output dtype, on the device
    position_ids: torch.Tensor  # [B, 2520, 2] int64, on the device
    num_soft_tokens: list[int]


class Gemma4ImagePrep:
    """Batched GPU image preparation; reuses pinned staging buffers between calls."""

    def __init__(self, device: torch.device | str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.device = torch.device(device)
        self.dtype = dtype
        self._pixels = torch.empty(0, dtype=torch.uint8, pin_memory=True)
        self._tables = torch.empty(0, dtype=torch.int32, pin_memory=True)
        self._staged: torch.cuda.Event | None = None
        self.last_table_bytes = 0  # metadata and weight bytes uploaded by the latest call

    def _staging(self, pixels: int, tables: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._staged is not None:  # the previous call's copies must finish before reuse
            self._staged.synchronize()
        if self._pixels.numel() < pixels:
            self._pixels = torch.empty(pixels, dtype=torch.uint8, pin_memory=True)
        if self._tables.numel() < tables:
            self._tables = torch.empty(tables, dtype=torch.int32, pin_memory=True)
        return self._pixels[:pixels], self._tables[:tables]

    def __call__(self, images: Sequence[npt.NDArray[np.uint8]]) -> Prepared:
        if not images:
            raise ValueError("no images")
        sizes = []
        for image in images:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("images must be HWC uint8 RGB arrays")
            height, width = int(image.shape[0]), int(image.shape[1])
            sizes.append((height, width, *target_size(height, width)))
        horizontal = [_weights(w, tw) for _, w, _, tw in sizes]
        vertical = [_weights(h, th) for h, _, th, _ in sizes]
        taps_h = max(a.taps for a in horizontal)
        taps_v = max(a.taps for a in vertical)
        count = len(images)
        meta = np.zeros((count, META), dtype=np.int32)
        blocks: list[npt.NDArray[np.int32]] = []
        src = mid = table = 0
        max_h = max_w3 = 0
        for i, ((h, w, th, tw), ax_h, ax_v) in enumerate(
            zip(sizes, horizontal, vertical, strict=True)
        ):
            rows_h, rows_v = _rows(ax_h, taps_h), _rows(ax_v, taps_v)
            meta[i, :8] = (h, w, th, tw, src, mid, table, table + rows_h.size)
            meta[i, 8:10] = (ax_h.precision, ax_v.precision)
            blocks += [rows_h.ravel(), rows_v.ravel()]
            table += rows_h.size + rows_v.size
            src += h * w * 3
            mid += h * tw * 3
            max_h, max_w3 = max(max_h, h), max(max_w3, 3 * tw)
        meta_size = count * META
        pixels, tables = self._staging(src, meta_size + table)
        host = pixels.numpy()
        for image, offset in zip(images, meta[:, 4], strict=True):
            host[offset : offset + image.size] = image.reshape(-1)
        host_tables = tables.numpy()
        host_tables[:meta_size] = meta.ravel()
        np.concatenate(blocks, out=host_tables[meta_size:])
        self.last_table_bytes = tables.nbytes
        device_pixels = pixels.to(self.device, non_blocking=True)
        device_tables = tables.to(self.device, non_blocking=True)
        cuda: Any = torch.cuda  # untyped Event constructor under strict mypy
        staged = cuda.Event()
        staged.record()
        self._staged = staged
        device_meta = device_tables[:meta_size]
        device_weights = device_tables[meta_size:]
        intermediate = torch.empty(mid, dtype=torch.uint8, device=self.device)
        out = torch.empty((count, MAX_PATCHES, PATCH_VALUES), dtype=self.dtype, device=self.device)
        positions = torch.empty((count, MAX_PATCHES, 2), dtype=torch.int64, device=self.device)
        _horizontal[(count, max_h, triton.cdiv(max_w3, HORIZONTAL_BLOCK))](
            device_pixels,
            intermediate,
            device_weights,
            device_meta,
            TAPS=taps_h,
            BLOCK=HORIZONTAL_BLOCK,
        )
        _vertical_patches[(count, MAX_PATCHES)](
            intermediate,
            out,
            positions,
            device_weights,
            device_meta,
            RESCALE,
            TAPS=taps_v,
            MAX_PATCHES=MAX_PATCHES,
        )
        tokens = [(th // PATCH) * (tw // PATCH) // 9 for _, _, th, tw in sizes]
        return Prepared(out, positions, tokens)
