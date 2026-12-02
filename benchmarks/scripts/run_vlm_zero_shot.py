"""BF16 VLM row on the RTX 3090: option logits on `cal_fit` and `val_eval`, plus Rule-1
synchronized timing. Metrics are computed separately (`score_s0.py`, `score_s1.py`) from the saved
logits. Without `--adapted-from` it scores the pinned unadapted snapshot (S0); with it, a snapshot
written by `merge_lora.py`, verified against the manifest hash its merge report recorded (S1).

    uv run --extra server python benchmarks/scripts/run_vlm_zero_shot.py \
        --model /path/to/basal-omni-1.0-mini \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1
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

from eo_triage.data import sar, taxonomy
from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable, sha256_file
from eo_triage.vlm import basal_runner, prompt

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
SPLITS = ("cal_fit", "val_eval")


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
        "--out-dir", type=Path, default=Path("/data/eo-nonrgb-vlm-triage/build/s0/vlm")
    )
    parser.add_argument(
        "--adapted-from", type=Path, help="merge report (S1) of the snapshot passed as --model"
    )
    parser.add_argument("--platform", default="rtx3090_server", help="platform flag (Rule 4)")
    parser.add_argument("--row", help="row name (default: by snapshot kind)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument(
        "--smoke", type=int, default=0, help="score only N tiles per split (no artifact)"
    )
    args = parser.parse_args()
    if args.warmup < 20 or args.iters < 200:
        raise ValueError("Rule 1 requires at least 20 warmup and 200 timed iterations")

    require_platform(args.platform)
    merge = None
    if args.adapted_from:
        merge = json.loads(args.adapted_from.read_text(encoding="utf-8"))
        basal_runner.verify_derived_snapshot(args.model, merge["snapshot"]["sha256sums_sha256"])
    else:
        basal_runner.verify_snapshot(args.model, full=not args.smoke)
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    out = args.out_dir / ("smoke" if args.smoke else "")
    out.mkdir(parents=True, exist_ok=True)

    srv = basal_runner.load_server(args.model)
    torch.cuda.reset_peak_memory_stats()
    meta: dict[str, Any] = {
        "row": args.row or ("adapted_bf16_lora_merged" if merge else "unadapted_bf16_zero_shot"),
        "platform": args.platform,
        "model": {
            "id": basal_runner.MODEL_ID,
            "revision": basal_runner.MODEL_REVISION,
            "weights_sha256": basal_runner.WEIGHTS_SHA256,
            "checksum_manifest_sha256": basal_runner.CHECKSUMS_SHA256,
            "snapshot_verified": "full" if merge or not args.smoke else "manifest_only",
            "engine": f"basal {basal_runner.BASAL_COMMIT} eager, BF16, media on, one option order",
        },
        "adaptation": None
        if merge is None
        else {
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
        "versions": gpu_versions(),
        "git_commit": git_commit(Path(".")),
        "command": command_line(),
        "splits": {},
    }

    for split in SPLITS:
        records = load_split(args.root, lock, split)
        if args.smoke:
            records = records[: args.smoke]
        logits, stock, digests, option_ids = [], [], [], set()
        temperature = None
        start = time.perf_counter()
        for i, record in enumerate(records):
            png = tile_png(args.root, record)
            body = basal_runner.request_body(prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, png)
            scored = basal_runner.score(srv, body)
            logits.append(scored.option_logits)
            stock.append(scored.stock_probabilities)
            digests.append(hashlib.sha256(png).hexdigest())
            option_ids.add(scored.option_token_ids)
            temperature = scored.stock_temperature
            if (i + 1) % 200 == 0:
                print(f"{split}: {i + 1}/{len(records)}", file=sys.stderr)
        elapsed = time.perf_counter() - start
        if len(option_ids) != 1:
            raise RuntimeError("option token IDs changed between tiles")
        path = out / f"{split}_logits.npz"
        np.savez(
            path,
            sample_ids=np.asarray([r["sample_id"] for r in records]),
            labels=np.asarray([r["label"] for r in records], dtype=np.int64),
            logits=np.asarray(logits, dtype=np.float64),
            stock_probabilities=np.asarray(stock, dtype=np.float64),
            input_png_sha256=np.asarray(digests),
        )
        meta["splits"][split] = {
            "count": len(records),
            "logits_path": portable(str(path)),
            "logits_sha256": sha256_file(path),
            "option_token_ids": list(next(iter(option_ids))),
            "stock_temperature": temperature,
            "wall_seconds_untimed_pass": round(elapsed, 3),
        }

    # Rule 1: synchronized end-to-end latency from the linear tile (false colour, PNG, processor,
    # one forward, readout), batch size 1, on val_eval tiles in locked order.
    records = load_split(args.root, lock, "val_eval")
    tiles = []
    for record in records[: args.warmup + args.iters]:
        data = (args.root / record["tile_relpath"]).read_bytes()
        tiles.append(np.load(io.BytesIO(data), allow_pickle=False))
    while len(tiles) < args.warmup + args.iters:
        tiles.extend(tiles[: args.warmup + args.iters - len(tiles)])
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
    meta["timing"] = {
        "scope": "end_to_end_from_linear_tile (false colour + PNG + processor + forward + readout)",
        "batch_size": 1,
        "warmup": args.warmup,
        "iters": args.iters,
        "sync": "torch.cuda.synchronize() at both boundaries, time.perf_counter",
        "p50_ms": percentile(samples_ms, 50),
        "p95_ms": percentile(samples_ms, 95),
        "p99_ms": percentile(samples_ms, 99),
        "mean_ms": mean_ms,
        "tiles_per_s": 1000.0 / mean_ms,
    }
    meta["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
    meta["raw_tile_bytes"] = taxonomy.RAW_TILE_BYTES
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta["timing"], indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
