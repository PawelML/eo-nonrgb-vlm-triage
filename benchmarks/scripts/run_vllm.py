"""S2 rows on basal's vLLM media path (vLLM 0.31.0): check parity, logits, Rule-1 timing.

Runs only in the vLLM environment (`/data/eo-nonrgb-vlm-triage/venv-vllm`). One mode per process:

- `--check`: the 738 `cal_fit` check tiles (never the 256 that calibrated the quantizer), with
  logit parity against `--reference` (an earlier logits archive with those tiles). Writes
  `artifacts/s2/<row>_check.json`. `val_eval` is not read.
- `--logits`: all of `cal_fit`, then `val_eval` once, in the eager row's archive format. Refuses to
  run before a passing check record exists, or when this row's `val_eval` archive already exists.
- `--time`: Rule-1 timing in a fresh process on distinct `val_eval` tiles (cache-cold; no labels
  read), and peak memory inside the vLLM worker. Writes `artifacts/s2/<row>_timing.json`.

`--prep fused` replaces the CPU tile preparation with the Gate S2 GPU kernels
(`eo_triage.prep.fused`): the composite is built on the GPU and the image processor runs as Triton
kernels; the request carries no PNG. In `--check` and `--logits` every fused composite is also
compared with the NumPy reference and mismatching pixels are counted.

The served checkpoint is verified against the manifest hash its producer recorded: the S1 merge
report for the BF16 snapshot, the S2 build record for a quantized one.

    /data/eo-nonrgb-vlm-triage/venv-vllm/bin/python benchmarks/scripts/run_vllm.py \
        --row vllm_bf16 --checkpoint /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1 \
        --provenance artifacts/s1/merge_parity.json \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1 --check \
        --reference /data/eo-nonrgb-vlm-triage/build/s1/vlm/cal_fit_logits.npz
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from eo_triage.data import sar, taxonomy
from eo_triage.eval.parity import logit_parity
from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable, sha256_file
from eo_triage.vlm import basal_runner, prompt, tiles, vllm_runner

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
CALIBRATION = Path("artifacts/s2/w4a16_calibration.json")
ARTIFACTS = Path("artifacts/s2")
# Largest check-tile argmax flip rate allowed before val_eval is read (fixed in the S2 spec before
# any number existed): engine drift for a BF16 row, quantization drift otherwise.
CHECK_FLIPS = {"bf16": 0.02, "quantized": 0.05}
KV_CACHE_BYTES = 2 * 2**30


def expected_sums(provenance: dict[str, Any]) -> str:
    if "snapshot" in provenance:  # S1 merge report
        return str(provenance["snapshot"]["sha256sums_sha256"])
    return str(provenance["output_sha256sums_sha256"])  # S2 build record


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def prep_stats(args: argparse.Namespace) -> dict[str, int] | None:
    """Kernel calls so far; raises if the fused image processor was bypassed."""
    prep = args.prep_engine
    if prep is None:
        return None
    if prep.fallbacks or not prep.calls:
        raise RuntimeError(
            f"fused image processor bypassed: {prep.calls} calls, {prep.fallbacks} fallbacks"
        )
    return {"kernel_calls": prep.calls, "fallbacks": prep.fallbacks}


def score_tile(srv: Any, prep: Any, linear: Any) -> Any:
    """One tile from its linear array, through the reference (CPU + PNG) or fused (GPU) path."""
    if prep is None:
        png = sar.png_bytes(sar.false_color(linear))
        body = basal_runner.request_body(prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, png)
        return vllm_runner.score(srv, body)
    from eo_triage.prep.fused import fused_media

    rgb = prep.image(linear)
    body = basal_runner.request_body(prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, b"")
    with fused_media(srv, rgb):
        return vllm_runner.score(srv, body)


def collect(
    srv: Any, root: Path, records: list[dict[str, Any]], label: str, prep: Any = None
) -> dict[str, Any]:
    logits, stock, digests, option_ids = [], [], [], set()
    temperature = None
    mismatched_pixels = 0
    start = time.perf_counter()
    for i, record in enumerate(records):
        linear = tiles.load_linear(root, record)
        reference_rgb = sar.false_color(linear)
        png = sar.png_bytes(reference_rgb)
        if prep is not None:
            mismatched_pixels += int((prep.image(linear) != reference_rgb).any(-1).sum())
        scored = score_tile(srv, prep, linear)
        logits.append(scored.option_logits)
        stock.append(scored.stock_probabilities)
        digests.append(hashlib.sha256(png).hexdigest())
        option_ids.add(scored.option_token_ids)
        temperature = scored.stock_temperature
        if (i + 1) % 200 == 0:
            print(f"{label}: {i + 1}/{len(records)}", file=sys.stderr, flush=True)
    if len(option_ids) != 1:
        raise RuntimeError("option token IDs changed between tiles")
    return {
        "sample_ids": np.asarray([r["sample_id"] for r in records]),
        "labels": np.asarray([r["label"] for r in records], dtype=np.int64),
        "logits": np.asarray(logits, dtype=np.float64),
        "stock_probabilities": np.asarray(stock, dtype=np.float64),
        "input_png_sha256": np.asarray(digests),
        "option_token_ids": list(next(iter(option_ids))),
        "stock_temperature": temperature,
        "wall_seconds_untimed_pass": round(time.perf_counter() - start, 3),
        "fused_composite_mismatched_pixels": mismatched_pixels if prep is not None else None,
    }


def save(path: Path, result: dict[str, Any]) -> dict[str, Any]:
    keys = ("sample_ids", "labels", "logits", "stock_probabilities", "input_png_sha256")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: result[k] for k in keys})
    return {
        "count": len(result["sample_ids"]),
        "logits_path": portable(str(path)),
        "logits_sha256": sha256_file(path),
        "option_token_ids": result["option_token_ids"],
        "stock_temperature": result["stock_temperature"],
        "wall_seconds_untimed_pass": result["wall_seconds_untimed_pass"],
        "fused_composite_mismatched_pixels": result["fused_composite_mismatched_pixels"],
    }


def logit_parity_subset(reference: Path, wanted: list[str], result: dict[str, Any]) -> Any:
    with np.load(reference, allow_pickle=False) as ref:
        index = {sample: i for i, sample in enumerate(ref["sample_ids"].tolist())}
        return logit_parity(ref["logits"][[index[s] for s in wanted]], result["logits"])


def check(args: argparse.Namespace, srv: Any, meta: dict[str, Any], lock: dict[str, Any]) -> None:
    manifest = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    wanted = manifest["check_sample_ids"]
    by_id = {r["sample_id"]: r for r in tiles.load_split(args.root, lock, "cal_fit")}
    if args.smoke:
        wanted = wanted[: args.smoke]
    records = [by_id[sample] for sample in wanted]
    result = collect(srv, args.root, records, "check", args.prep_engine)
    entry = save(args.out_dir / "check_logits.npz", result)
    if args.smoke:
        print(f"smoke parity {logit_parity_subset(args.reference, wanted, result)}")
        return
    with np.load(args.reference, allow_pickle=False) as ref:
        index = {sample: i for i, sample in enumerate(ref["sample_ids"].tolist())}
        reference = ref["logits"][[index[sample] for sample in wanted]]
    parity = logit_parity(reference, result["logits"])
    meta["fused_prep"] = prep_stats(args)
    kind = "quantized" if args.vllm_quantization or not args.row.endswith("bf16") else "bf16"
    record = {
        **meta,
        "mode": "check",
        "check_tiles": {
            "source": "cal_fit check part (not the quantizer calibration tiles)",
            "manifest": str(CALIBRATION),
            "manifest_sha256": sha256_file(CALIBRATION),
            "count": len(records),
        },
        "logits": entry,
        "reference": {"path": portable(str(args.reference)), "sha256": sha256_file(args.reference)},
        "parity": parity,
        "accuracy_check_tiles": float(np.mean(result["logits"].argmax(1) == result["labels"])),
        "reference_accuracy_check_tiles": float(np.mean(reference.argmax(1) == result["labels"])),
        "max_flip_rate": CHECK_FLIPS[kind],
        "passed": parity["argmax_flip_rate"] <= CHECK_FLIPS[kind],
    }
    (args.artifacts_dir / f"{args.row}_check.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"parity": parity, "passed": record["passed"]}, indent=1), file=sys.stderr)


def logits(args: argparse.Namespace, srv: Any, meta: dict[str, Any], lock: dict[str, Any]) -> None:
    gate = args.artifacts_dir / f"{args.row}_check.json"
    if not gate.exists() or not json.loads(gate.read_text())["passed"]:
        raise RuntimeError(f"{gate} is missing or failed; val_eval is not read")
    target = args.out_dir / "val_eval_logits.npz"
    if target.exists():
        raise RuntimeError(f"{target} exists: val_eval is read once per finished variant")
    meta["check_record"] = {"path": str(gate), "sha256": sha256_file(gate)}
    meta["splits"] = {}
    for split in ("cal_fit", "val_eval"):
        result = collect(
            srv, args.root, tiles.load_split(args.root, lock, split), split, args.prep_engine
        )
        meta["splits"][split] = save(args.out_dir / f"{split}_logits.npz", result)
    meta["fused_prep"] = prep_stats(args)
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n")


def timing(args: argparse.Namespace, srv: Any, meta: dict[str, Any], lock: dict[str, Any]) -> None:
    # Same scope as the eager rows: linear tile -> false colour -> PNG -> processor -> forward ->
    # readout, batch 1, val_eval tiles in locked order. Every tile is distinct, so no image is
    # served from vLLM's multimodal or prefix cache.
    records = tiles.load_split(args.root, lock, "val_eval")[: args.warmup + args.iters]
    linear = [tiles.load_linear(args.root, r) for r in records]
    if len({hashlib.sha256(a.tobytes()).hexdigest() for a in linear}) != len(linear):
        raise RuntimeError("timing tiles are not distinct; vLLM's caches would serve repeats")
    rpc = vllm_runner.rpc
    meta["startup_peak_allocated_bytes"] = sum(rpc(srv, "peak_benchmark_gpu_memory"))
    meta["steady_allocated_bytes"] = sum(rpc(srv, "allocated_gpu_memory"))
    rpc(srv, "reset_benchmark_gpu_memory")
    samples_ms: list[float] = []
    for i, tile in enumerate(linear):
        t0 = time.perf_counter()
        score_tile(srv, args.prep_engine, tile)
        if i >= args.warmup:
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = statistics.fmean(samples_ms)
    meta["timing"] = {
        "scope": "end_to_end_from_linear_tile (false colour + PNG + processor + forward + readout)"
        if args.prep_engine is None
        else "end_to_end_from_linear_tile (GPU composite + GPU image prep + forward + readout)",
        "batch_size": 1,
        "warmup": args.warmup,
        "iters": args.iters,
        "sync": "LLM.generate returns after the engine's output is on the host; perf_counter",
        "cache": "cold: distinct tiles, fresh process",
        "p50_ms": percentile(samples_ms, 50),
        "p95_ms": percentile(samples_ms, 95),
        "p99_ms": percentile(samples_ms, 99),
        "mean_ms": mean_ms,
        "tiles_per_s": 1000.0 / mean_ms,
    }
    peak = sum(rpc(srv, "peak_benchmark_gpu_memory"))
    meta["serving_peak_allocated_bytes"] = peak
    meta["peak_vram_gib"] = peak / 2**30
    meta["raw_tile_bytes"] = taxonomy.RAW_TILE_BYTES
    meta["fused_prep"] = prep_stats(args)
    (args.artifacts_dir / f"{args.row}_timing.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta["timing"], indent=1), file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", required=True, help="row name, e.g. vllm_bf16, vllm_w4a16")
    parser.add_argument("--checkpoint", type=Path, required=True, help="served model folder")
    parser.add_argument(
        "--provenance", type=Path, required=True, help="S1 merge report or S2 build record"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--platform", default="rtx3090_server")
    parser.add_argument("--out-dir", type=Path, help="default /data/.../build/s2/<row>")
    parser.add_argument("--kv-cache-bytes", type=int, default=KV_CACHE_BYTES)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--reference", type=Path, help="logits archive for --check parity")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS)
    parser.add_argument(
        "--vllm-quantization", help="online weight quantization of a BF16 checkpoint, e.g. fp8"
    )
    parser.add_argument(
        "--smoke", type=int, default=0, help="--check on the first N check tiles, no artifact"
    )
    parser.add_argument("--prep", choices=("reference", "fused"), default="reference")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--logits", action="store_true")
    mode.add_argument("--time", action="store_true")
    args = parser.parse_args()
    if args.warmup < 20 or args.iters < 200:
        raise ValueError("Rule 1 requires at least 20 warmup and 200 timed iterations")
    if args.check and args.reference is None:
        raise ValueError("--check needs --reference")
    args.out_dir = args.out_dir or Path("/data/eo-nonrgb-vlm-triage/build/s2") / args.row
    commit = git_commit(Path("."))
    require_platform(args.platform)
    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    sums = expected_sums(provenance)
    basal_runner.verify_derived_snapshot(args.checkpoint, sums)
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if args.smoke and not args.check:
        raise ValueError("--smoke only applies to --check")
    if args.smoke:
        args.out_dir = args.out_dir / "smoke"
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    srv = vllm_runner.load_server(
        args.checkpoint, kv_cache_bytes=args.kv_cache_bytes, quantization=args.vllm_quantization
    )
    meta: dict[str, Any] = {
        "row": args.row,
        "platform": args.platform,
        "checkpoint": {
            "path": portable(str(args.checkpoint)),
            "sha256sums_sha256": sums,
            "provenance": str(args.provenance),
            "provenance_sha256": sha256_file(args.provenance),
        },
        "engine": "basal 50ce799 --mode vllm --media on, one option order, max-len "
        f"{vllm_runner.MAX_MODEL_LEN}, explicit KV pool {args.kv_cache_bytes} bytes",
        "vllm_quantization": args.vllm_quantization,
        "prep": args.prep,
        "readout": "option-code log-probabilities (processed_logprobs over the allowed codes)",
        "prompt": {"version": prompt.PROMPT_VERSION, "options": list(prompt.OPTIONS)},
        "lock_sha256": sha256_file(args.lock),
        "versions": tiles.runtime_versions(("vllm", "transformers", "basal", "compressed-tensors")),
        "git_commit": commit,
        "command": command_line(),
    }
    with contextlib.ExitStack() as stack:
        args.prep_engine = None
        if args.prep == "fused":
            from transformers import AutoProcessor

            from eo_triage.prep.fused import FusedTilePrep

            auto: Any = AutoProcessor
            processor = auto.from_pretrained(str(args.checkpoint))
            args.prep_engine = stack.enter_context(
                FusedTilePrep(type(processor.image_processor), host_output=True).serving()
            )
        if args.check:
            check(args, srv, meta, lock)
        elif args.logits:
            logits(args, srv, meta, lock)
        else:
            timing(args, srv, meta, lock)
    if args.prep_engine is not None:
        print(f"fused prep: {prep_stats(args)}", file=sys.stderr)


if __name__ == "__main__":
    main()
