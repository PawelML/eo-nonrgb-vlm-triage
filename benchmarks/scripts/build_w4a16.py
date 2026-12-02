"""S2 phase 1: build a GPTQ W4A16 checkpoint of the merged S1 model with llm-compressor.

Runs only in the quantization environment (`/data/eo-nonrgb-vlm-triage/venv-quant`, llm-compressor
0.15.0). The calibration inputs are the 256 `cal_fit` tiles saved by `build_w4a16_calibration.py`;
their SHA-256 and IDs are checked against the committed manifest before use. `val_eval` is never
read. Recipe and hook: `eo_triage.quant.gptq`. The output folder gets its own `SHA256SUMS`.

Adapted from basal-omni-inference-opt benchmarks/scripts/build_w4a16.py (commit e292235),
Apache-2.0.

    /data/eo-nonrgb-vlm-triage/venv-quant/bin/python benchmarks/scripts/build_w4a16.py \
        --model /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1 \
        --calibration /data/eo-nonrgb-vlm-triage/build/s2/w4a16_calibration_inputs.pt \
        --output /data/eo-nonrgb-vlm-triage/models/eo-s2-w4a16-gptq
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable, sha256_file
from eo_triage.quant import gptq
from eo_triage.vlm.tiles import runtime_versions

MANIFEST = Path("artifacts/s2/w4a16_calibration.json")
ARTIFACT = Path("artifacts/s2/w4a16_build.json")
SKIP_COPY = {"config.json", "SHA256SUMS", "model.safetensors", "model.safetensors.index.json"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path, help="cal_fit inputs (.pt)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="first N samples only (smoke, no artifact)")
    args = parser.parse_args()
    commit = git_commit(Path("."))
    require_platform("rtx3090_server")
    from llmcompressor import oneshot
    from torch.utils.data import DataLoader
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256_file(args.model / "SHA256SUMS") != manifest["model"]["snapshot_sha256sums_sha256"]:
        raise RuntimeError("--model is not the snapshot the calibration inputs were captured from")
    if sha256_file(args.calibration) != manifest["inputs_file_sha256"]:
        raise RuntimeError("calibration inputs do not match the committed cal_fit manifest")
    saved = torch.load(args.calibration, weights_only=True)
    if saved["sample_ids"] != manifest["calibration_sample_ids"]:
        raise RuntimeError("calibration sample IDs do not match the manifest")
    overlap = set(saved["sample_ids"]) & set(manifest["check_sample_ids"])
    if manifest["source_split"] != "cal_fit" or overlap:
        raise RuntimeError("calibration data must be the cal_fit calibration part only")
    inputs = saved["inputs"][: args.limit]
    sample_ids = saved["sample_ids"][: args.limit]
    for item in inputs:
        item["pixel_values"] = item["pixel_values"].to(torch.bfloat16)
    loader: Any = DataLoader(inputs, batch_size=1, shuffle=False, collate_fn=lambda batch: batch[0])

    start = time.perf_counter()
    model: Any = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    counters = gptq.share_kv_per_sample(model, len(sample_ids))
    torch.cuda.reset_peak_memory_stats()
    oneshot(
        model=model,
        recipe=gptq.gptq_modifier(),
        dataset=loader,
        processor=AutoTokenizer.from_pretrained(args.model),
        num_calibration_samples=len(sample_ids),
        pipeline="sequential",
    )
    calibrate_s = time.perf_counter() - start
    passes = sorted({calls[0] / len(sample_ids) for calls in counters})
    if passes[0] < 1 or any(p != int(p) for p in passes):
        raise RuntimeError(f"attention calls are not whole passes over the samples: {passes}")
    quantized = [
        name
        for name, module in model.named_modules()
        if getattr(module, "quantization_scheme", None) is not None
    ]
    if args.output.exists():
        raise RuntimeError(f"{args.output} exists; choose a new output directory")
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output, save_compressed=True)
    for source in args.model.iterdir():
        if source.is_file() and source.name not in SKIP_COPY:
            shutil.copy2(source, args.output / source.name)
    files = sorted(p for p in args.output.iterdir() if p.is_file())
    sums = "".join(f"{sha256_file(p)}  {p.name}\n" for p in files)
    (args.output / "SHA256SUMS").write_text(sums, encoding="utf-8")
    weights = sorted(args.output.glob("*.safetensors"))
    record = {
        "gate": "S2",
        "row": "vllm_w4a16",
        "platform": "rtx3090_server",
        "git_commit": commit,
        "command": command_line(),
        "versions": runtime_versions(
            ("transformers", "llmcompressor", "compressed-tensors", "auto-round")
        ),
        "licences": {
            "llmcompressor": "Apache-2.0",
            "compressed-tensors": "Apache-2.0",
            "auto-round": "Apache-2.0",
        },
        "base_model": {
            "path": portable(str(args.model)),
            "sha256sums_sha256": sha256_file(args.model / "SHA256SUMS"),
        },
        "recipe": gptq.RECIPE,
        "calibration": {
            "source_split": "cal_fit",
            "manifest": str(MANIFEST),
            "manifest_sha256": sha256_file(MANIFEST),
            "inputs_file_sha256": manifest["inputs_file_sha256"],
            "samples": len(sample_ids),
            "smoke_limit": args.limit,
        },
        "quantized_modules": len(quantized),
        "attention_passes_per_sample": passes,
        "calibrate_seconds": calibrate_s,
        "calibrate_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "output": portable(str(args.output)),
        "output_sha256sums_sha256": sha256_file(args.output / "SHA256SUMS"),
        "weights": {path.name: sha256_file(path) for path in weights},
        "weights_bytes": sum(path.stat().st_size for path in weights),
        "llmcompressor_version": version("llmcompressor"),
    }
    print(json.dumps({k: v for k, v in record.items() if k != "recipe"}, indent=1), flush=True)
    if args.limit is None:
        ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
        ARTIFACT.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
