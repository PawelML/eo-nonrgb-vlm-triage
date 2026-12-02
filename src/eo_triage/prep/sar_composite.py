"""OpenAI Triton kernel for the Sentinel-1 false-colour composite (Gate S2 tile-prep kernel).

Computes `eo_triage.data.sar.false_color` on the GPU from the linear (2, H, W) VV/VH tile: validity
mask, dB conversion with the floor, the three fixed-range channels, rounding to `uint8`, and black
invalid pixels, as one elementwise kernel writing the (H, W, 3) image.

It follows the NumPy arithmetic exactly, so the image is meant to be bit-identical to the
reference: the dB conversion runs in float64 (`libdevice.log10`, then a cast to float32, as
`to_db` does), the 1e-4 floor is formed in float64 (Triton float literals are float32), and the
scaling runs in float32 with IEEE division (`div_rn`) and round-half-to-even (`rint`). A residual
difference could come only from float64 `log10` differing from NumPy's by one ulp at a float32
rounding tie; the parity runs count mismatching pixels instead of assuming none.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from eo_triage.data import sar

BLOCK = 1024


@triton.jit  # type: ignore[untyped-decorator]
def _scale(values, low: tl.constexpr, high: tl.constexpr):  # type: ignore[no-untyped-def]
    clipped = tl.minimum(tl.maximum(values, low), high)
    scaled = tl.math.div_rn(clipped - low, high - low) * 255.0
    return libdevice.rint(scaled)


@triton.jit
def _db(values, valid):  # type: ignore[no-untyped-def]
    wide = tl.where(valid, values, 1.0).to(tl.float64)
    floor = tl.full(values.shape, 1.0, tl.float64) / 10000.0  # 10 ** (DB_FLOOR / 10) in float64
    db = (10.0 * libdevice.log10(tl.maximum(wide, floor))).to(tl.float32)
    return tl.where(valid, db, -40.0)


@triton.jit  # type: ignore[untyped-decorator]
def _composite(  # type: ignore[no-untyped-def]
    src_ptr,
    out_ptr,
    n,
    VV_LOW: tl.constexpr,
    VV_HIGH: tl.constexpr,
    VH_LOW: tl.constexpr,
    VH_HIGH: tl.constexpr,
    RATIO_LOW: tl.constexpr,
    RATIO_HIGH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = index < n
    vv = tl.load(src_ptr + index, mask=inside, other=1.0)
    vh = tl.load(src_ptr + n + index, mask=inside, other=1.0)
    # finite and strictly positive (NaN fails every comparison, +inf exceeds FLT_MAX)
    valid = (vv > 0.0) & (vh > 0.0) & (vv <= 3.4028234663852886e38) & (vh <= 3.4028234663852886e38)
    db_vv = _db(vv, valid)
    db_vh = _db(vh, valid)
    red = _scale(db_vv, VV_LOW, VV_HIGH)
    green = _scale(db_vh, VH_LOW, VH_HIGH)
    blue = _scale(db_vv - db_vh, RATIO_LOW, RATIO_HIGH)
    red = tl.where(valid, red, 0.0).to(tl.uint8)
    green = tl.where(valid, green, 0.0).to(tl.uint8)
    blue = tl.where(valid, blue, 0.0).to(tl.uint8)
    tl.store(out_ptr + index * 3, red, mask=inside)
    tl.store(out_ptr + index * 3 + 1, green, mask=inside)
    tl.store(out_ptr + index * 3 + 2, blue, mask=inside)


class SarComposite:
    """Linear (2, H, W) float32 tile -> (H, W, 3) uint8 composite on the GPU."""

    def __init__(self, device: torch.device | str = "cuda"):
        self.device = torch.device(device)
        self._staging = torch.empty(0, dtype=torch.float32, pin_memory=True)
        self._staged: Any = None

    def __call__(self, linear: npt.NDArray[np.floating]) -> torch.Tensor:
        if linear.ndim != 3 or linear.shape[0] != 2:
            raise ValueError("expected a (2, H, W) VV/VH array")
        _, height, width = linear.shape
        count = 2 * height * width
        if self._staged is not None:  # the previous host-to-device copy must finish first
            self._staged.synchronize()
        if self._staging.numel() < count:
            self._staging = torch.empty(count, dtype=torch.float32, pin_memory=True)
        host = self._staging[:count]
        host.numpy()[:] = np.asarray(linear, dtype=np.float32).reshape(-1)
        source = host.to(self.device, non_blocking=True)
        cuda: Any = torch.cuda  # untyped Event constructor under strict mypy
        self._staged = cuda.Event()
        self._staged.record()
        out = torch.empty((height, width, 3), dtype=torch.uint8, device=self.device)
        n = height * width
        _composite[(triton.cdiv(n, BLOCK),)](
            source,
            out,
            n,
            VV_LOW=sar.VV_DB_RANGE[0],
            VV_HIGH=sar.VV_DB_RANGE[1],
            VH_LOW=sar.VH_DB_RANGE[0],
            VH_HIGH=sar.VH_DB_RANGE[1],
            RATIO_LOW=sar.RATIO_DB_RANGE[0],
            RATIO_HIGH=sar.RATIO_DB_RANGE[1],
            BLOCK=BLOCK,
        )
        return out

    def host(self, linear: npt.NDArray[np.floating]) -> npt.NDArray[np.uint8]:
        """The composite copied back to the host (the engines take a host image)."""
        array: npt.NDArray[np.uint8] = self(linear).cpu().numpy()
        return array
