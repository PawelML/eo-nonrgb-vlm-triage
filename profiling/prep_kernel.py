"""Tile-prep kernel on the RTX 3090: parity on every tile, then Rule-1 timing (Gate S2).

Part (a) checks the fused path (GPU false-colour composite, then the fused Gemma 4 image prep)
against the reference processor on every tile of `cal_fit` and of `val_eval`, reported per split.
Part (b) times three batch-1 variants on the first warmup + iters `cal_fit` tiles. Only tile inputs
are read; no label is used. Each variant is also an NVTX range, so the run can be profiled with
Nsight Systems:

    nsys profile -t cuda,nvtx,osrt --capture-range=none -o <file> \
        <python> profiling/prep_kernel.py --model <snapshot> --root <root>

Usage:

    uv run --extra server python profiling/prep_kernel.py \
        --model /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1 \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
import transformers
from PIL import Image

from eo_triage.data import sar
from eo_triage.platform import require_platform
from eo_triage.prep.gemma4_image_prep import Gemma4ImagePrep, Prepared
from eo_triage.prep.sar_composite import SarComposite
from eo_triage.provenance import command_line, git_commit, portable, sha256_file
from eo_triage.vlm import tiles

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
OUT = Path("artifacts/s2/tile_prep_kernel.json")
PARITY_SPLITS = ("cal_fit", "val_eval")
MAX_SOFT_TOKENS = 280
VARIANTS = ("reference_cpu", "fused_gpu_resident", "fused_host_output")
SYNC = (
    "torch.cuda.synchronize() before and after every sample; time.perf_counter(); "
    "batch 1; milliseconds; warmup samples discarded"
)
T = TypeVar("T")


def parity_split(
    root: Path,
    records: list[dict[str, Any]],
    split: str,
    composite: SarComposite,
    prep: Gemma4ImagePrep,
    processor: Any,
    prep_fp32: Gemma4ImagePrep,
) -> dict[str, Any]:
    """Compare the fused path with the reference processor on every tile of one split."""
    device = prep.device
    stats: dict[str, Any] = {
        "tiles": 0,
        "composite_pixels": 0,
        "composite_mismatch_pixels": 0,
        "composite_mismatch_tiles": 0,
        "bf16_not_bitwise_tiles": 0,
        "max_abs_error": 0.0,
        "fp32_output_max_abs_error": 0.0,
        "fp32_output_not_bitwise_tiles": 0,
        "position_mismatch_tiles": 0,
        "num_soft_tokens_mismatch_tiles": 0,
    }
    for index, record in enumerate(records, 1):
        linear = tiles.load_linear(root, record)
        reference_rgb = sar.false_color(linear)
        fused_rgb = composite.host(linear)
        differs = np.any(fused_rgb != reference_rgb, axis=-1)
        image = Image.open(io.BytesIO(sar.png_bytes(reference_rgb))).convert("RGB")
        reference = processor(images=[image], max_soft_tokens=MAX_SOFT_TOKENS, return_tensors="pt")
        prepared: Prepared = prep([fused_rgb])

        ref_fp32 = reference["pixel_values"].to(device, torch.float32)
        ref_bf16 = reference["pixel_values"].to(torch.bfloat16).to(device)
        fused_pixels = prepared.pixel_values
        stats["bf16_not_bitwise_tiles"] += int(not torch.equal(fused_pixels, ref_bf16))
        error = (fused_pixels.float() - ref_fp32).abs().max()
        stats["max_abs_error"] = max(stats["max_abs_error"], float(error.item()))
        # the same kernels with float32 output, against the processor's float32 output
        wide = prep_fp32([fused_rgb]).pixel_values
        stats["fp32_output_not_bitwise_tiles"] += int(not torch.equal(wide, ref_fp32))
        wide_error = float((wide - ref_fp32).abs().max().item())
        stats["fp32_output_max_abs_error"] = max(stats["fp32_output_max_abs_error"], wide_error)

        # positions are compared as int64, the processor's dtype
        ref_positions = reference["image_position_ids"].to(device, torch.int64)
        stats["position_mismatch_tiles"] += int(
            not torch.equal(prepared.position_ids, ref_positions)
        )
        ref_tokens = np.asarray(reference["num_soft_tokens_per_image"]).reshape(-1).tolist()
        stats["num_soft_tokens_mismatch_tiles"] += int(
            list(prepared.num_soft_tokens) != [int(t) for t in ref_tokens]
        )

        mismatched = int(differs.sum())
        stats["tiles"] += 1
        stats["composite_pixels"] += int(differs.size)
        stats["composite_mismatch_pixels"] += mismatched
        stats["composite_mismatch_tiles"] += int(mismatched > 0)
        if index % 200 == 0:
            print(f"[{split}] {index}/{len(records)} tiles", file=sys.stderr, flush=True)
    stats["bitwise_exact"] = bool(
        stats["composite_mismatch_pixels"] == 0
        and stats["bf16_not_bitwise_tiles"] == 0
        and stats["position_mismatch_tiles"] == 0
        and stats["num_soft_tokens_mismatch_tiles"] == 0
    )
    return stats


def timed(name: str, sink: list[float], run: Callable[[], T]) -> T:
    """One synchronized sample of `run`, also an NVTX range called `name`."""
    nvtx: Any = torch.cuda.nvtx  # untyped in torch; typed as Any so strict mypy accepts the calls
    torch.cuda.synchronize()
    nvtx.range_push(name)
    start = time.perf_counter()
    result = run()
    torch.cuda.synchronize()
    sink.append((time.perf_counter() - start) * 1000.0)
    nvtx.range_pop()
    return result


def reference_cpu(processor: Any, linear: Any) -> Any:
    image = Image.open(io.BytesIO(sar.png_bytes(sar.false_color(linear)))).convert("RGB")
    return processor(images=[image], max_soft_tokens=MAX_SOFT_TOKENS, return_tensors="pt")


def fused_gpu(composite: SarComposite, prep: Gemma4ImagePrep, linear: Any) -> Prepared:
    rgb = composite(linear).cpu().numpy()
    return prep([np.asarray(Image.fromarray(rgb))])


def fused_host(
    composite: SarComposite, prep: Gemma4ImagePrep, linear: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    out = fused_gpu(composite, prep, linear)
    return out.pixel_values.cpu(), out.position_ids.cpu()


def summarise(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": mean,
        "tiles_per_s": 1000.0 / mean,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="snapshot (image processor)")
    parser.add_argument("--root", type=Path, required=True, help="dataset root")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.warmup < 20 or args.iters < 200:
        raise ValueError("Rule 1 requires at least 20 warmup and 200 timed iterations")

    commit = git_commit(Path("."))
    require_platform("rtx3090_server")
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    auto: Any = transformers.AutoProcessor
    processor: Any = auto.from_pretrained(str(args.model)).image_processor
    composite = SarComposite("cuda")
    prep = Gemma4ImagePrep("cuda", torch.bfloat16)
    prep_fp32 = Gemma4ImagePrep("cuda", torch.float32)

    parity: dict[str, Any] = {}
    for split in PARITY_SPLITS:
        records = tiles.load_split(args.root, lock, split)
        parity[split] = parity_split(
            args.root, records, split, composite, prep, processor, prep_fp32
        )

    count = args.warmup + args.iters
    cal_fit = tiles.load_split(args.root, lock, "cal_fit")
    if len(cal_fit) < count:
        raise ValueError(f"cal_fit has {len(cal_fit)} tiles, fewer than {count} needed")
    linears = [tiles.load_linear(args.root, record) for record in cal_fit[:count]]  # before timing

    variants: dict[str, Callable[[Any], Any]] = {
        "reference_cpu": partial(reference_cpu, processor),
        "fused_gpu_resident": partial(fused_gpu, composite, prep),
        "fused_host_output": partial(fused_host, composite, prep),
    }
    samples: dict[str, list[float]] = {name: [] for name in VARIANTS}
    for linear in linears:
        for name, run in variants.items():
            timed(name, samples[name], partial(run, linear))

    timing = {name: summarise(samples[name][args.warmup :]) for name in VARIANTS}
    reference_mean = timing["reference_cpu"]["mean_ms"]
    result: dict[str, Any] = {
        "gate": "S2",
        "work_item": "tile-prep kernel parity and timing",
        "platform": "rtx3090_server",
        "git_commit": commit,
        "command": command_line(),
        "lock_sha256": sha256_file(args.lock),
        "model": {
            "path": portable(str(args.model)),
            "sha256sums_sha256": sha256_file(args.model / "SHA256SUMS"),
        },
        "versions": tiles.runtime_versions(("transformers", "torch", "triton")),
        "parity": {
            "splits_read": list(PARITY_SPLITS),
            "criterion": "max_abs_error <= 1e-3 against the reference processor (plan, Gate S2)",
            "note": "max_abs_error compares the served BF16 output with the float32 processor "
            "output, so it includes BF16 rounding; fp32_output_* use float32 kernel output",
            "per_split": parity,
        },
        "timing": {
            "method": SYNC,
            "split_read": "cal_fit",
            "warmup": args.warmup,
            "timed_tiles": args.iters,
            "batch": 1,
            "variants": timing,
            "speedup_vs_reference": {
                name: reference_mean / timing[name]["mean_ms"]
                for name in ("fused_gpu_resident", "fused_host_output")
            },
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name in VARIANTS:
        print(f"{name}: mean {timing[name]['mean_ms']:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
