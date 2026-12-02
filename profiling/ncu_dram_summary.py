"""Sum the DRAM bytes and kernel time per NVTX range of `profiling/prep_dram.py` (Gate S2).

Reads the `ncu --csv --log-file` log of the workload (one row per kernel per metric) and keeps the
rows whose NVTX range is `unfused_torch`, `fused_composite` or `fused_image_prep`. The range is
found in any cell of the row, because the NVTX column name varies across ncu versions. Per range it
sums kernel launches, DRAM read and write bytes and GPU time, and divides each total by `--tiles`.
Rows whose value is `n/a` or empty are skipped.

Units: `--csv` prints base units by default (bytes, nanoseconds). Scaled names (Kbyte, usecond, ...)
are converted with ncu's SI factors (1000 per prefix). The output is written to a JSON file.

    /opt/nvidia/nsight-compute/2025.3.1/ncu --version      (run by this script)
    uv run python profiling/ncu_dram_summary.py --log <out>.csv --tiles 5
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from eo_triage.provenance import command_line, git_commit, portable, sha256_file

RANGES = ("unfused_torch", "fused_composite", "fused_image_prep")
FUSED = ("fused_composite", "fused_image_prep")
METRICS = {"dram__bytes_read.sum": "read", "dram__bytes_write.sum": "write"}
TIME_METRIC = "gpu__time_duration.sum"
BYTE_UNITS = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}
TIME_UNITS = {"nsecond": 1.0, "ns": 1.0, "usecond": 1e3, "us": 1e3, "msecond": 1e6, "ms": 1e6}
NCU = Path("/opt/nvidia/nsight-compute/2025.3.1/ncu")
OUT = Path("artifacts/s2/tile_prep_dram.json")
PROFILE_COMMAND = (
    "/opt/nvidia/nsight-compute/2025.3.1/ncu --nvtx "
    "--nvtx-include 'unfused_torch/' --nvtx-include 'fused_composite/' "
    "--nvtx-include 'fused_image_prep/' "
    "--metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum "
    "--csv --log-file <out>.csv .venv/bin/python profiling/prep_dram.py --root <root>"
)


def read_rows(lines: Iterable[str]) -> list[dict[str, str]]:
    """Rows of an `ncu --csv` log keyed by its header (the row starting with ID); others skipped."""
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    for cells in csv.reader(lines):
        if header is None:
            if cells[:1] == ["ID"]:
                header = cells
            continue
        if len(cells) == len(header):
            rows.append(dict(zip(header, cells, strict=True)))
    if header is None:
        raise ValueError("no ncu CSV header (a row starting with ID) found")
    return rows


def range_of(row: dict[str, str]) -> str | None:
    """The workload range of a row, found by matching words in any of its cells."""
    found = {name for cell in row.values() for name in RANGES if name in re.findall(r"\w+", cell)}
    if len(found) > 1:
        raise ValueError(f"row {row.get('ID')} matches several ranges: {sorted(found)}")
    return found.pop() if found else None


def amount(row: dict[str, str], metric: str) -> float:
    """The metric value of a row in base units (bytes, or nanoseconds for kernel time)."""
    units = BYTE_UNITS if metric in METRICS else TIME_UNITS
    unit = row["Metric Unit"]
    if unit not in units:
        raise ValueError(f"unsupported unit {unit!r} for {row['Metric Name']}")
    return float(row["Metric Value"].replace(",", "")) * units[unit]


def summarise(rows: list[dict[str, str]], tiles: int) -> dict[str, Any]:
    """Per range: launches, DRAM read and write bytes, GPU time (ns), totals and per-tile values."""
    stats: dict[str, dict[str, Any]] = {
        name: {"ids": set(), "read": 0.0, "write": 0.0, "time": 0.0} for name in RANGES
    }
    for row in rows:
        name = range_of(row)
        if name is None:
            continue
        stats[name]["ids"].add(row["ID"])
        metric = row.get("Metric Name", "")
        value = row.get("Metric Value", "").strip()
        if value in ("", "n/a") or (metric not in METRICS and metric != TIME_METRIC):
            continue
        key = METRICS.get(metric, "time")
        stats[name][key] += amount(row, metric)

    out: dict[str, Any] = {}
    for name in RANGES:
        group = stats[name]
        total = group["read"] + group["write"]
        out[name] = {
            "kernel_launches": len(group["ids"]),
            "dram_read_bytes": group["read"],
            "dram_write_bytes": group["write"],
            "dram_total_bytes": total,
            "gpu_time_ns": group["time"],
            "per_tile": {
                "kernel_launches": len(group["ids"]) / tiles,
                "dram_read_bytes": group["read"] / tiles,
                "dram_write_bytes": group["write"] / tiles,
                "dram_total_bytes": total / tiles,
                "gpu_time_ns": group["time"] / tiles,
            },
        }
    if out["fused_composite"]["kernel_launches"] != tiles:
        raise ValueError("fused_composite should launch one kernel per measured tile (--tiles)")
    fused_total = sum(out[name]["dram_total_bytes"] for name in FUSED)
    if fused_total <= 0:
        raise ValueError("no DRAM bytes in the fused ranges; was the log profiled with --metrics?")
    out["unfused_over_fused_dram_bytes"] = out["unfused_torch"]["dram_total_bytes"] / fused_total
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True, help="ncu --csv --log-file output")
    parser.add_argument("--tiles", type=int, default=5, help="measured tiles of the workload")
    parser.add_argument("--ncu", type=Path, default=NCU, help="ncu binary (for its version)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.tiles < 1:
        raise ValueError("--tiles must be at least 1")

    with args.log.open(encoding="utf-8") as handle:
        rows = read_rows(handle)
    ranges = summarise(rows, args.tiles)
    version = subprocess.run(
        [str(args.ncu), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    result: dict[str, Any] = {
        "gate": "S2",
        "work_item": "tile-prep DRAM traffic: unfused PyTorch versus fused Triton (ncu)",
        "platform": "rtx3090_server",
        "git_commit": git_commit(Path(".")),
        "command": command_line(),
        "profile_command": PROFILE_COMMAND,
        "measured_tiles": args.tiles,
        "ncu": {"path": portable(str(args.ncu)), "version": version},
        "log": {"path": portable(str(args.log)), "sha256": sha256_file(args.log)},
        "note": "ncu counts kernels only: the host round trip and the host-to-device copy add no "
        "DRAM bytes here, and kernel time excludes them too",
        "ranges": ranges,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"unfused / fused DRAM bytes: {ranges['unfused_over_fused_dram_bytes']:.3f}")


if __name__ == "__main__":
    main()
