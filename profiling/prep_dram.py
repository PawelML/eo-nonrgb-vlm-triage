"""Unfused PyTorch versus fused Triton tile prep: DRAM traffic workload for ncu (Gate S2).

Runs the Sentinel-1 tile preparation of `cal_fit` tiles on the GPU two ways, so that `ncu` can
count the DRAM bytes each path moves:

- `unfused_torch`: ordinary PyTorch ops on the GPU, one kernel per op (validity, dB, scaling,
  resize, patchify). It is a traffic baseline, not a bit-exact copy of the processor.
- `fused_composite`, then `fused_image_prep`: the Triton composite kernel, then `Gemma4ImagePrep`.
  `Gemma4ImagePrep` takes host arrays, so the composite is copied to the host between the two ranges
  (that device-to-host copy is in neither range). The host-to-device copy inside `Gemma4ImagePrep`
  is included in `fused_image_prep`. ncu profiles kernels only, so neither copy adds DRAM bytes.

Warmup tiles run without NVTX ranges; the measured tiles run each path inside its range. Only tile
inputs are read; no label is used. Run on the RTX 3090 only:

    /opt/nvidia/nsight-compute/2025.3.1/ncu --nvtx --nvtx-include "unfused_torch/" \
        --nvtx-include "fused_composite/" --nvtx-include "fused_image_prep/" \
        --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
        --csv --log-file <out>.csv .venv/bin/python profiling/prep_dram.py --root <root>

`profiling/ncu_dram_summary.py --log <out>.csv --tiles 5` then sums the bytes and kernel time per
NVTX range. `--tiles` must match the `--tiles` given here.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import triton

from eo_triage.data import sar
from eo_triage.prep.gemma4_image_prep import MAX_PATCHES, PATCH, RESCALE, Gemma4ImagePrep
from eo_triage.prep.sar_composite import BLOCK, _composite
from eo_triage.vlm import tiles

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
SIDE = 768  # processor target side for these tiles (48 x 48 real patches)
GRID = SIDE // PATCH
REAL_PATCHES = GRID * GRID


def load_tiles(root: Path, lock_path: Path, count: int) -> list[torch.Tensor]:
    """The first `count` linear cal_fit tiles as contiguous float32 tensors on the GPU."""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    records = tiles.load_split(root, lock, "cal_fit")
    if len(records) < count:
        raise ValueError(f"cal_fit has {len(records)} tiles, fewer than {count} needed")
    out = []
    for record in records[:count]:
        host = np.ascontiguousarray(tiles.load_linear(root, record), dtype=np.float32)
        out.append(torch.from_numpy(host).to("cuda"))
    return out


def _scale(values: torch.Tensor, low: float, high: float) -> torch.Tensor:
    clipped = torch.clamp(values, low, high)
    scaled = (clipped - low) / (high - low) * 255.0
    return torch.round(scaled).to(torch.uint8)


def unfused_torch(linear_gpu: torch.Tensor) -> torch.Tensor:
    """Tile prep as ordinary PyTorch ops on the GPU, one kernel per op (the traffic baseline).

    The radiometric contract is that of `eo_triage.data.sar.false_color`, then the processor's
    resize, rescale and patch layout. The bicubic resize here is not required to be bit-exact with
    the processor (the fused path is the one checked for parity); the baseline exists to compare
    DRAM traffic. Returns the (2520, 768) BF16 patches, zero-padded like the processor.
    """
    valid = torch.isfinite(linear_gpu).all(dim=0) & (linear_gpu > 0).all(dim=0)
    safe = torch.where(valid[None], linear_gpu, 1.0)
    floor = 10.0 ** (sar.DB_FLOOR / 10.0)
    db = (10.0 * torch.log10(torch.clamp(safe.double(), min=floor))).float()
    db = torch.where(valid[None], db, sar.DB_FLOOR)
    rgb = torch.stack(
        [
            _scale(db[0], sar.VV_DB_RANGE[0], sar.VV_DB_RANGE[1]),
            _scale(db[1], sar.VH_DB_RANGE[0], sar.VH_DB_RANGE[1]),
            _scale(db[0] - db[1], sar.RATIO_DB_RANGE[0], sar.RATIO_DB_RANGE[1]),
        ]
    )
    rgb = rgb.masked_fill(~valid[None], 0)
    resized = F.interpolate(
        rgb.float()[None],
        size=(SIDE, SIDE),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    )
    pixels = torch.round(resized).clamp(0, 255) * RESCALE
    image = pixels[0].permute(1, 2, 0)  # (768, 768, 3), channel last
    patches = (
        image.reshape(GRID, PATCH, GRID, PATCH, 3)
        .permute(0, 2, 1, 3, 4)  # patch row, patch column, then 16 x 16 x 3
        .reshape(REAL_PATCHES, PATCH * PATCH * 3)
    )
    padded = F.pad(patches, (0, 0, 0, MAX_PATCHES - REAL_PATCHES))
    return padded.to(torch.bfloat16)


def fused_composite(linear_gpu: torch.Tensor) -> torch.Tensor:
    """The `_composite` Triton kernel, launched as `SarComposite.__call__` launches it."""
    if not linear_gpu.is_contiguous():
        raise ValueError("expected a contiguous float32 (2, H, W) tensor")
    _, height, width = linear_gpu.shape
    out = torch.empty((height, width, 3), dtype=torch.uint8, device=linear_gpu.device)
    n = height * width
    _composite[(triton.cdiv(n, BLOCK),)](
        linear_gpu,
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


@contextmanager
def scope(name: str, measured: bool) -> Iterator[None]:
    """A synchronized block; also an NVTX range called `name` when `measured` (warmup has none)."""
    nvtx: Any = torch.cuda.nvtx  # untyped in torch; typed as Any as in profile_tile_prep.py
    torch.cuda.synchronize()
    if measured:
        nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.synchronize()
        if measured:
            nvtx.range_pop()


def run_tile(linear_gpu: torch.Tensor, prep: Gemma4ImagePrep, measured: bool) -> None:
    with scope("unfused_torch", measured):
        unfused_torch(linear_gpu)
    with scope("fused_composite", measured):
        rgb = fused_composite(linear_gpu)
    host = rgb.cpu().numpy()  # device-to-host copy, outside both ranges
    with scope("fused_image_prep", measured):
        prep([host])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="dataset root")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--tiles", type=int, default=5, help="measured tiles (ncu summary --tiles)")
    parser.add_argument("--warmup", type=int, default=2, help="tiles run without NVTX ranges")
    args = parser.parse_args()
    if args.tiles < 1 or args.warmup < 0:
        raise ValueError("--tiles must be at least 1 and --warmup at least 0")

    linears = load_tiles(args.root, args.lock, args.warmup + args.tiles)  # before any measured work
    prep = Gemma4ImagePrep("cuda", torch.bfloat16)
    for linear in linears[: args.warmup]:
        run_tile(linear, prep, measured=False)
    for linear in linears[args.warmup :]:
        run_tile(linear, prep, measured=True)
    print(f"{args.tiles} measured tiles on {torch.cuda.get_device_name(0)}", flush=True)


if __name__ == "__main__":
    main()
