"""Tile-preparation share of the end-to-end time: eager BF16 engine, merged S1 model, RTX 3090.

Splits the Rule-1 path (linear tile -> false colour -> PNG -> request body -> basal score) into
stages on `cal_fit` tiles only, so the Gate S2 decision on a fused Triton tile-prep kernel rests on
measured shares. No `val_eval` tile and no label is read.

Every stage is bracketed by torch.cuda.synchronize() and timed with time.perf_counter(). Each stage
is also an NVTX range named after the stage (the processor call is `prep_processor`), so the same
run can be profiled with Nsight Systems:

    nsys profile -t cuda,nvtx,osrt --capture-range=none -o <file> \
        <python> profiling/profile_tile_prep.py --model <snapshot> --root <root>

Usage:

    uv run --extra server python profiling/profile_tile_prep.py \
        --model /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1 \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from eo_triage.data import sar
from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable, sha256_file
from eo_triage.vlm import basal_runner, prompt, tiles

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
MERGE_REPORT = Path("artifacts/s1/merge_parity.json")
OUT = Path("artifacts/s2/tile_prep_profile.json")
RULE = (
    "Triton tile-prep kernel only if preparation (false colour + PNG + request + media decode "
    "+ processor) is >= 10% of mean end-to-end time"
)
THRESHOLD = 0.10
SYNC = (
    "torch.cuda.synchronize() before and after every stage and around the processor call; "
    "time.perf_counter(); milliseconds"
)
STAGES = (
    "prep_false_colour",
    "prep_png_encode",
    "prep_request",
    "request_body",
    "prepare",
    "processor",
    "engine",
)


@contextmanager
def stage(name: str, sink: list[float]) -> Iterator[None]:
    """Synchronized timing of one block, also an NVTX range called `name`."""
    nvtx: Any = torch.cuda.nvtx  # untyped in torch; typed as Any so strict mypy accepts the calls
    torch.cuda.synchronize()
    nvtx.range_push(name)
    start = time.perf_counter()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        sink.append((time.perf_counter() - start) * 1000.0)
        nvtx.range_pop()


def pct(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q))


def summarise(values: np.ndarray, e2e: np.ndarray) -> dict[str, float]:
    mean = float(values.mean())
    return {
        "p50_ms": pct(values, 50),
        "p95_ms": pct(values, 95),
        "p99_ms": pct(values, 99),
        "mean_ms": mean,
        "share_of_mean_e2e": mean / float(e2e.mean()),
        "share_of_p50_e2e": pct(values, 50) / pct(e2e, 50),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="merged snapshot")
    parser.add_argument("--root", type=Path, required=True, help="dataset root")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--merge-report", type=Path, default=MERGE_REPORT)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--engine",
        choices=("eager", "vllm"),
        default="eager",
        help="vllm: basal's vLLM media path (run from the vLLM environment)",
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        help="build record of a quantized --model (default: the S1 merge report)",
    )
    args = parser.parse_args()
    if args.warmup < 20 or args.iters < 200:
        raise ValueError("Rule 1 requires at least 20 warmup and 200 timed iterations")

    commit = git_commit(Path("."))
    require_platform("rtx3090_server")
    merge = json.loads(args.merge_report.read_text(encoding="utf-8"))
    sums = merge["snapshot"]["sha256sums_sha256"]
    if args.provenance:
        sums = json.loads(args.provenance.read_text(encoding="utf-8"))["output_sha256sums_sha256"]
    basal_runner.verify_derived_snapshot(args.model, sums)

    count = args.warmup + args.iters
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    records = tiles.load_split(args.root, lock, "cal_fit")
    if len(records) < count:
        raise ValueError(f"cal_fit has {len(records)} tiles, fewer than {count} needed")
    # Disk reads happen before the timed pipeline starts.
    linears = [tiles.load_linear(args.root, record) for record in records[:count]]

    if args.engine == "vllm":
        from eo_triage.vlm import vllm_runner

        srv = vllm_runner.load_server(args.model, kv_cache_bytes=2 * 2**30)
        score: Any = vllm_runner.score
        # vLLM runs the HF processor in this (front-end) process; it may call it more than once
        # per request, so the calls are summed.
        proc_cls: Any = type(
            __import__("transformers").AutoProcessor.from_pretrained(str(args.model))
        )
    else:
        srv = basal_runner.load_server(args.model)
        score = basal_runner.score
        proc_cls = type(srv.backend.proc)
    proc_call = proc_cls.__call__
    processor_calls: list[float] = []
    samples: dict[str, list[float]] = {name: [] for name in STAGES}

    def counted_call(self: Any, *call_args: Any, **call_kwargs: Any) -> Any:
        with stage("prep_processor", processor_calls):
            return proc_call(self, *call_args, **call_kwargs)

    with patch.object(proc_cls, "__call__", counted_call):
        for linear in linears:
            processor_calls.clear()
            with stage("prep_false_colour", samples["prep_false_colour"]):
                rgb = sar.false_color(linear)
            with stage("prep_png_encode", samples["prep_png_encode"]):
                png = sar.png_bytes(rgb)
            with stage("prep_request", samples["prep_request"]):
                with stage("request_body", samples["request_body"]):
                    body = basal_runner.request_body(
                        prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, png
                    )
                with stage("prepare", samples["prepare"]):
                    basal_runner.prepare(srv, body)  # score() repeats this inside the engine
            with stage("engine", samples["engine"]):
                score(srv, body)
            if args.engine == "eager" and len(processor_calls) != 1:
                raise RuntimeError(
                    f"expected one processor call per tile, got {len(processor_calls)}"
                )
            samples["processor"].append(sum(processor_calls))

    # Discard the warmup tiles, then derive per-tile values. Prepare is inside the engine, so it
    # is not added to end-to-end; it is part of prep_total only.
    def arr(name: str) -> np.ndarray:
        return np.asarray(samples[name][args.warmup :], dtype=np.float64)

    fc, png_ms, rb = arr("prep_false_colour"), arr("prep_png_encode"), arr("request_body")
    prep_ms, proc_ms, eng = arr("prepare"), arr("processor"), arr("engine")
    e2e = fc + png_ms + rb + eng
    prep_total = fc + png_ms + rb + prep_ms + proc_ms
    per_stage = {name: arr(name) for name in STAGES}
    per_stage["forward_and_readout"] = eng - proc_ms - prep_ms
    per_stage["end_to_end"] = e2e
    per_stage["prep_total"] = prep_total

    share = float(prep_total.mean()) / float(e2e.mean())
    result: dict[str, Any] = {
        "gate": "S2",
        "work_item": "tile-prep profile",
        "platform": "rtx3090_server",
        "git_commit": commit,
        "command": command_line(),
        "lock_sha256": sha256_file(args.lock),
        "model": {
            "path": portable(str(args.model)),
            "sha256sums_sha256": sums,
            "merge_report": portable(str(args.merge_report)),
            "merge_report_sha256": sha256_file(args.merge_report),
        },
        "versions": tiles.runtime_versions(("transformers", "basal", "vllm")),
        "split_read": "cal_fit",
        "tiles": count,
        "warmup": args.warmup,
        "timed_tiles": args.iters,
        "sync": SYNC,
        "engine": args.engine,
        "processor_calls_per_tile": 1 if args.engine == "eager" else "summed per tile",
        "stages": {name: summarise(values, e2e) for name, values in per_stage.items()},
        "decision": {
            "rule": RULE,
            "threshold": THRESHOLD,
            "prep_total_share_of_mean_e2e": share,
            "triton_kernel_warranted": bool(share >= THRESHOLD),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"prep_total share of mean end-to-end: {share:.3f}", flush=True)


if __name__ == "__main__":
    main()
