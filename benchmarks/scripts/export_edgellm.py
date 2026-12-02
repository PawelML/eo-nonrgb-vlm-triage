# Copied from basal-omni-inference-opt benchmarks/scripts/export_edgellm.py (commit e292235), Apache-2.0; adapted for S4.  # noqa: E501
"""S4: export the repacked W4A16 checkpoint to TensorRT-Edge-LLM ONNX, with a build record.

Runs `tensorrt-edgellm-export` (0.10.0) on the AutoGPTQ repack of the S2 GPTQ weights with
the option-code output vocabulary, and records the checksum of every exported file. Inputs
are checked against their committed records first. Run in the Edge-LLM export environment.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from shlex import join

from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable
from eo_triage.provenance import sha256_file as sha256

REPACK = Path("artifacts/s4/w4a16_repack_autogptq.json")
VOCAB = Path("artifacts/s4/vocab_map.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="AutoGPTQ repack")
    parser.add_argument("--vocab", required=True, type=Path, help="vocab_map directory")
    parser.add_argument("--source", required=True, type=Path, help="Edge-LLM source tree")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--artifact", type=Path, help="export record JSON to write")
    args = parser.parse_args()
    require_platform("rtx3090_server")
    repack, vocab = json.loads(REPACK.read_text()), json.loads(VOCAB.read_text())
    weights = args.checkpoint / "model.safetensors"
    if sha256(weights) != repack["weights"]["model.safetensors"]:
        raise RuntimeError("checkpoint does not match the committed repack record")
    if sha256(args.vocab / "vocab_map.safetensors") != vocab["vocab_map_sha256"]:
        raise RuntimeError("vocab map does not match the committed record")
    if args.output.exists():
        raise RuntimeError(f"{args.output} exists; choose a new output directory")
    source_commit = subprocess.check_output(
        ["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True
    ).strip()
    source_diff = subprocess.check_output(
        ["git", "-C", str(args.source), "diff", "--stat"], text=True
    ).strip()
    exporter = Path(sys.executable).with_name("tensorrt-edgellm-export")
    command = [
        str(exporter),
        str(args.checkpoint),
        str(args.output),
        "--skip-audio",
        "--reduced-vocab-dir",
        str(args.vocab),
    ]
    start = time.perf_counter()
    subprocess.run(command, check=True)
    seconds = time.perf_counter() - start
    files = sorted(p for p in args.output.rglob("*") if p.is_file())
    record = {
        "schema_version": "1.0",
        "gate": "S4",
        "platform": "rtx3090_server",
        "git_commit": git_commit(Path(".")),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "export_command": portable(join(command)),
        "software": {
            "python": sys.version.split()[0],
            "tensorrt_edgellm": version("tensorrt-edgellm"),
            "tensorrt_edgellm_source_commit": source_commit,
            "tensorrt_edgellm_source_diff": source_diff,
            "torch": version("torch"),
            "transformers": version("transformers"),
            "onnx": version("onnx"),
            "nvidia_modelopt": version("nvidia-modelopt"),
        },
        "inputs": {
            "repack_record": str(REPACK),
            "checkpoint_sha256": repack["weights"]["model.safetensors"],
            "calibration_split": repack["source"]["calibration_split"],
            "vocab_record": str(VOCAB),
            "vocab_map_sha256": vocab["vocab_map_sha256"],
        },
        "export_seconds": seconds,
        "output": str(args.output),
        "files": {
            str(p.relative_to(args.output)): {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in files
        },
    }
    print(json.dumps({k: v for k, v in record.items() if k != "files"}, indent=1), flush=True)
    if args.artifact is not None:
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        args.artifact.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
