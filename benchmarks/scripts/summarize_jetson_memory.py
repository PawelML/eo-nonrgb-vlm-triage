# Copied from basal-omni-inference-opt benchmarks/scripts/summarize_jetson_memory.py (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.  # noqa: E501
"""S4: model memory footprint of the Jetson latency runs (a measured number, not a pass/fail).

Reads `bench_jetson.py` records and the tegrastats logs they name. For each run it reports:

- `/proc/meminfo`: idle MemAvailable (before the engines load) minus the lowest MemAvailable
  during the run, with and without the benchmark's own pinned input images;
- tegrastats: the first sample's RAM used (before the engines load) and the peak.

The model footprint is the meminfo peak minus the pinned images, the largest over the runs. The
S4 plan sets no memory target, so the record reports the number only. Runs on the Jetson (numpy
only).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eo_triage.edge.board import require_jetson, run, tegrastats
from eo_triage.provenance import command_line, sha256_file


def summarize(path: Path) -> dict[str, Any]:
    bench = json.loads(path.read_text())
    log = Path(bench["tegrastats_log"]["path"]).expanduser()
    if sha256_file(log) != bench["tegrastats_log"]["sha256"]:
        raise ValueError(f"{log} does not match {path}")
    samples = [
        s for s in tegrastats(log, float(bench["tegrastats_start_offset_s"])) if "ram_mb" in s
    ]
    memory = bench["memory_kb"]
    peak_kb = int(memory["peak_used_vs_idle_available"])
    images = int(bench["inputs"]["pinned_image_bytes"])
    return {
        "record": {
            "path": str(path),
            "sha256": sha256_file(path),
            "git_commit": bench["git_commit"],
        },
        "power": bench["power"],
        "batch_size": bench["batch_size"],
        "image_path": bench["image_path"],
        "meminfo": {
            "idle_mem_available_kb": memory["idle_before_load"]["MemAvailable"],
            "min_mem_available_kb": memory["min_available"],
            "peak_used_vs_idle_gb": peak_kb * 1024 / 1e9,
            "pinned_image_gb": images / 1e9,
            "peak_used_without_images_gb": (peak_kb * 1024 - images) / 1e9,
        },
        "tegrastats": {
            "samples": len(samples),
            "first_sample_offset_s": samples[0]["t"],
            "ram_used_first_mb": samples[0]["ram_mb"],
            "ram_used_peak_mb": max(s["ram_mb"] for s in samples),
            "ram_used_peak_minus_first_gb": (
                max(s["ram_mb"] for s in samples) - samples[0]["ram_mb"]
            )
            * 2**20
            / 1e9,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", nargs="+", required=True, type=Path, help="latency records")
    parser.add_argument("--artifact", required=True, type=Path)
    args = parser.parse_args()
    require_jetson()
    runs = [summarize(path) for path in args.bench]
    footprint = max(r["meminfo"]["peak_used_without_images_gb"] for r in runs)
    record = {
        "schema_version": "1.0",
        "gate": "S4",
        "platform": "jetson_edge_verified",
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "definition": (
            "model footprint = idle MemAvailable before the engines load minus the lowest "
            "MemAvailable during the run, minus the benchmark's pinned input images; the largest "
            "over the runs. GB = 1e9 bytes. The tegrastats RAM rise is reported beside it. No "
            "target is set: the number is reported as measured."
        ),
        "runs": runs,
        "model_footprint_gb": footprint,
        "tegrastats_ram_rise_gb_max": max(
            r["tegrastats"]["ram_used_peak_minus_first_gb"] for r in runs
        ),
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"model_footprint_gb": footprint}))


if __name__ == "__main__":
    main()
