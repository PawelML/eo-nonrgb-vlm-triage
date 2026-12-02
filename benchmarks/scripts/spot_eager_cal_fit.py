"""Gate S5 reproducibility spot check: adapted BF16 eager on the first N `cal_fit` tiles.

Reads only the `cal_fit` split (the locked order, first N records). It never reads the
`val_eval` split. It scores the tiles exactly as `run_vlm_zero_shot.py` does, records Rule-1
synchronized timing on the same tiles (cycled to warm-up + timed iterations), and compares the
option logits with a reference archive (the RTX 3090 eager `cal_fit` logits) by top-1 flips.
The pass rule is fixed in `docs/specs/s5-summary.md`, section 2.

    uv run --extra server python benchmarks/scripts/spot_eager_cal_fit.py \
        --model /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1 \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1 \
        --adapted-from artifacts/s1/merge_parity.json --platform colab_a100_sm80 \
        --row adapted_bf16_eager_colab_a100 --reference <rtx3090 cal_fit logits .npz> \
        --out-dir /data/eo-nonrgb-vlm-triage/build/s5/spot \
        --artifact artifacts/s5/spot_eager_cal_fit.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eo_triage.data import sar
from eo_triage.eval.parity import SPOT_FLIP_RATE_MAX, spot_parity
from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable, sha256_file
from eo_triage.vlm import basal_runner, prompt

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
SPLIT = "cal_fit"
SCHEMA_VERSION = "1.0"


def load_split(root: Path, lock: dict[str, Any], split: str) -> list[dict[str, Any]]:
    path = root / f"{split}.jsonl"
    if sha256_file(path) != lock["splits"][split]["records_sha256"]:
        raise ValueError(f"{path} does not match the lockfile")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(records) != lock["splits"][split]["count"]:
        raise ValueError(f"{split}: record count differs from the lockfile")
    return records


def tile_png(root: Path, record: dict[str, Any]) -> bytes:
    data = (root / record["tile_relpath"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["file_sha256"]:
        raise ValueError(f"{record['sample_id']}: tile does not match its locked SHA-256")
    linear = np.load(io.BytesIO(data), allow_pickle=False)
    return sar.png_bytes(sar.false_color(linear))


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def gpu_versions() -> dict[str, Any]:
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    name, driver = (part.strip() for part in smi.splitlines()[0].split(","))
    return {
        "gpu": torch.cuda.get_device_name(0),
        "nvidia_smi_gpu": name,
        "driver": driver,
        "cuda_runtime": torch.version.cuda,
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "basal": version("basal"),
        "python": platform.python_version(),
        "machine": platform.machine(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument(
        "--adapted-from", type=Path, required=True, help="merge report (S1) of --model"
    )
    parser.add_argument("--platform", required=True, help="platform flag (Rule 4)")
    parser.add_argument("--row", required=True, help="row name")
    parser.add_argument("--limit", type=int, default=100, help="first N cal_fit tiles")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--reference", type=Path, required=True, help="reference cal_fit .npz")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True, help="output JSON")
    args = parser.parse_args()
    if args.warmup < 20 or args.iters < 200:
        raise ValueError("Rule 1 requires at least 20 warmup and 200 timed iterations")
    if args.limit < 1:
        raise ValueError("--limit must be at least 1")

    require_platform(args.platform)
    merge = json.loads(args.adapted_from.read_text(encoding="utf-8"))
    basal_runner.verify_derived_snapshot(args.model, merge["snapshot"]["sha256sums_sha256"])
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    records = load_split(args.root, lock, SPLIT)
    if args.limit > len(records):
        raise ValueError(f"--limit {args.limit} exceeds the {len(records)} {SPLIT} records")
    records = records[: args.limit]

    srv = basal_runner.load_server(args.model)
    torch.cuda.reset_peak_memory_stats()
    versions = gpu_versions()

    logits, option_ids = [], set()
    start = time.perf_counter()
    for i, record in enumerate(records):
        png = tile_png(args.root, record)
        body = basal_runner.request_body(prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, png)
        scored = basal_runner.score(srv, body)
        logits.append(scored.option_logits)
        option_ids.add(scored.option_token_ids)
        if (i + 1) % 20 == 0:
            print(f"{SPLIT}: {i + 1}/{len(records)}", file=sys.stderr)
    elapsed = time.perf_counter() - start
    if len(option_ids) != 1:
        raise RuntimeError("option token IDs changed between tiles")

    sample_ids = np.asarray([r["sample_id"] for r in records])
    logits_arr = np.asarray(logits, dtype=np.float64)
    logits_path = args.out_dir / f"{SPLIT}_first{args.limit}_logits.npz"
    np.savez(logits_path, sample_ids=sample_ids, logits=logits_arr)

    with np.load(args.reference, allow_pickle=False) as reference:
        parity, flip_ok = spot_parity(
            reference["sample_ids"].tolist(),
            reference["logits"],
            sample_ids.tolist(),
            logits_arr,
            SPOT_FLIP_RATE_MAX,
        )

    # Rule 1: synchronized end-to-end latency from the linear tile (false colour, PNG, processor,
    # one forward, readout), batch size 1, on the same cal_fit tiles cycled to warmup + iters.
    total = args.warmup + args.iters
    tiles = []
    for record in records[:total]:
        data = (args.root / record["tile_relpath"]).read_bytes()
        tiles.append(np.load(io.BytesIO(data), allow_pickle=False))
    tiles = [tiles[i % len(tiles)] for i in range(total)]
    samples_ms: list[float] = []
    for i, linear in enumerate(tiles):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        png = sar.png_bytes(sar.false_color(linear))
        body = basal_runner.request_body(prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, png)
        basal_runner.score(srv, body)
        torch.cuda.synchronize()
        if i >= args.warmup:
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = statistics.fmean(samples_ms)
    peak_vram_gib = torch.cuda.max_memory_allocated() / 2**30

    artifact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "gate": "S5",
        "row": args.row,
        "platform": args.platform,
        "git_commit": git_commit(Path(".")),
        "command": command_line(),
        "versions": versions,
        "model": {
            "id": basal_runner.MODEL_ID,
            "revision": basal_runner.MODEL_REVISION,
            "weights_sha256": basal_runner.WEIGHTS_SHA256,
            "checksum_manifest_sha256": basal_runner.CHECKSUMS_SHA256,
            "snapshot_verified": "full",
            "engine": f"basal {basal_runner.BASAL_COMMIT} eager, BF16, media on, one option order",
        },
        "adaptation": {
            "merge_report": portable(str(args.adapted_from)),
            "merge_report_sha256": sha256_file(args.adapted_from),
            "snapshot_sha256sums_sha256": merge["snapshot"]["sha256sums_sha256"],
            "snapshot_weights_sha256": merge["snapshot"]["files"].get("model.safetensors"),
            "run_dir": merge["run_dir"],
            "adapter_sha256": merge["adapter_sha256"],
        },
        "prompt": {
            "version": prompt.PROMPT_VERSION,
            "state": prompt.STATE,
            "instructions": prompt.INSTRUCTIONS,
            "options": list(prompt.OPTIONS),
        },
        "lock_sha256": sha256_file(args.lock),
        "split": SPLIT,
        "limit": args.limit,
        "logits": {
            "path": portable(str(logits_path)),
            "sha256": sha256_file(logits_path),
            "option_token_ids": list(next(iter(option_ids))),
            "wall_seconds_untimed_pass": round(elapsed, 3),
        },
        "timing": {
            "scope": "end_to_end_from_linear_tile "
            "(false colour + PNG + processor + forward + readout)",
            "batch_size": 1,
            "warmup": args.warmup,
            "iters": args.iters,
            "sync": "torch.cuda.synchronize() at both boundaries, time.perf_counter",
            "tiles": f"first {args.limit} {SPLIT} tiles, cycled",
            "p50_ms": percentile(samples_ms, 50),
            "p95_ms": percentile(samples_ms, 95),
            "p99_ms": percentile(samples_ms, 99),
            "mean_ms": mean_ms,
            "tiles_per_s": 1000.0 / mean_ms,
        },
        "peak_vram_gib": peak_vram_gib,
        "reference": {
            "path": portable(str(args.reference)),
            "sha256": sha256_file(args.reference),
        },
        "parity": parity,
        "checks": {"top1_flip_rate_le_2_percent": flip_ok},
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(artifact, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"parity": parity, "checks": artifact["checks"]}, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
