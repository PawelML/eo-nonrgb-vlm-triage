# Copied from basal-omni-inference-opt benchmarks/scripts/build_jetson_engines.py (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.  # noqa: E501
"""S4: build the TensorRT engines on the physical Jetson from the exported ONNX, with a record.

Checks the copied ONNX against the committed export record, then runs the runtime's own
`llm_build` and `visual_build`. The record ties the engines back through the export and repack
records to the S2 GPTQ build (`artifacts/s2/w4a16_build.json`: recipe and `cal_fit` calibration)
and lists every engine file's size and SHA-256. Runs only on the Jetson in 40W mode.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from eo_triage.edge.board import (
    EXPORT_RECORD,
    REPACK_RECORD,
    TENSORRT_EDGELLM,
    board,
    plugin_env,
    power_mode,
    require_jetson,
    run,
    runtime_binaries,
)
from eo_triage.provenance import command_line, portable, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, type=Path, help="exported ONNX root")
    parser.add_argument("--runtime", required=True, type=Path, help="Edge-LLM build directory")
    parser.add_argument("--engines", required=True, type=Path, help="new engine root")
    parser.add_argument("--max-input-len", type=int, default=512)
    parser.add_argument("--max-kv-cache", type=int, default=1024)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--max-image-tokens-per-image", type=int, default=280)
    parser.add_argument("--artifact", required=True, type=Path)
    args = parser.parse_args()
    require_jetson()
    mode = power_mode()
    export = json.loads(EXPORT_RECORD.read_text())
    for name, item in export["files"].items():
        if sha256_file(args.onnx / name) != item["sha256"]:
            raise RuntimeError(f"{name} does not match the export record")
    if args.engines.exists():
        raise RuntimeError(f"{args.engines} exists; choose a new engine directory")
    max_image_tokens = args.max_batch_size * args.max_image_tokens_per_image
    commands = {
        "llm": [
            str(args.runtime / "examples/llm/llm_build"),
            f"--onnxDir={args.onnx / 'llm'}",
            f"--engineDir={args.engines / 'llm'}",
            f"--maxInputLen={args.max_input_len}",
            f"--maxKVCacheCapacity={args.max_kv_cache}",
            f"--maxBatchSize={args.max_batch_size}",
        ],
        "visual": [
            str(args.runtime / "examples/multimodal/visual_build"),
            f"--onnxDir={args.onnx / 'visual'}",
            f"--engineDir={args.engines}",
            f"--maxImageTokens={max_image_tokens}",
            f"--maxImageTokensPerImage={args.max_image_tokens_per_image}",
        ],
    }
    seconds = {}
    for name, command in commands.items():
        start = time.perf_counter()
        subprocess.run(command, check=True, env=plugin_env(args.runtime))
        seconds[name] = time.perf_counter() - start
    files = sorted(p for p in args.engines.rglob("*") if p.is_file())
    repack = json.loads(REPACK_RECORD.read_text())
    gptq = json.loads(Path(repack["source"]["build_record"]).read_text())
    record = {
        "schema_version": "1.0",
        "gate": "S4",
        "platform": "jetson_edge_verified",
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "build_commands": {k: portable(shlex.join(v)) for k, v in commands.items()},
        "hardware": board(),
        "power": mode,
        "software": {
            "tensorrt_edgellm": TENSORRT_EDGELLM,
            "runtime_dir": portable(str(args.runtime)),
            "runtime_binaries_sha256": runtime_binaries(args.runtime),
        },
        "quantization": {
            "weights": "S2 W4A16 GPTQ, repacked losslessly to the runtime's AutoGPTQ layout",
            "repack_record": str(REPACK_RECORD),
            "repack_source": repack["source"],
            "quantizer": f"GPTQ W4A16 (S2 build record {gptq['git_commit'][:12]})",
            "quantizer_settings": gptq["recipe"],
            "calibration": gptq["calibration"],
            "export_record": str(EXPORT_RECORD),
            "export_inputs": export["inputs"],
        },
        "settings": {
            "max_input_len": args.max_input_len,
            "max_kv_cache_capacity": args.max_kv_cache,
            "max_batch_size": args.max_batch_size,
            "max_image_tokens": max_image_tokens,
            "max_image_tokens_per_image": args.max_image_tokens_per_image,
        },
        "build_seconds": seconds,
        "engine_bytes_total": sum(p.stat().st_size for p in files),
        "files": {
            str(p.relative_to(args.engines)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in files
        },
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("build_seconds", "engine_bytes_total")}, indent=1))


if __name__ == "__main__":
    main()
