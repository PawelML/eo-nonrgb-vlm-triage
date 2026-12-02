"""Summarise an Nsight Systems capture of `profiling/prep_kernel.py` into a small JSON (Gate S2).

The capture and its CSV exports stay on /data (git-ignored); this keeps the per-kernel GPU times of
the three Triton kernels and the NVTX ranges of the three timed variants, with the report's hash.

    nsys profile -t cuda,nvtx,osrt -o <dir>/prep_kernel <python> profiling/prep_kernel.py \
        --model <snapshot> --root <root> --out <dir>/tile_prep_kernel_under_nsys.json
    nsys stats -r cuda_gpu_kern_sum,nvtx_sum -f csv -o <dir>/prep_kernel <dir>/prep_kernel.nsys-rep
    uv run python profiling/nsys_prep_summary.py --capture <dir>/prep_kernel
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any

from eo_triage.provenance import command_line, git_commit, portable, sha256_file

KERNELS = ("_composite", "_horizontal", "_vertical_patches")
RANGES = ("reference_cpu", "fused_gpu_resident", "fused_host_output")
FIELDS = {"Instances": "instances", "Med (ns)": "median_ns", "Avg (ns)": "mean_ns"}
OUT = Path("artifacts/s2/tile_prep_kernel_nsys.json")


def rows(path: Path, key: str, wanted: tuple[str, ...]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row[key].lstrip(":")
            if name in wanted:
                out[name] = {label: float(row[field]) for field, label in FIELDS.items()}
    missing = set(wanted) - set(out)
    if missing:
        raise ValueError(f"{path} lacks {sorted(missing)}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True, help="prefix of the .nsys-rep")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report = args.capture.with_suffix(".nsys-rep")
    kernels = rows(Path(f"{args.capture}_cuda_gpu_kern_sum.csv"), "Name", KERNELS)
    ranges = rows(Path(f"{args.capture}_nvtx_sum.csv"), "Range", RANGES)
    version = subprocess.run(["nsys", "--version"], capture_output=True, text=True, check=True)
    result: dict[str, Any] = {
        "gate": "S2",
        "work_item": "tile-prep kernel Nsight Systems summary",
        "platform": "rtx3090_server",
        "git_commit": git_commit(Path(".")),
        "command": command_line(),
        "nsys_version": version.stdout.strip(),
        "report": {"path": portable(str(report)), "sha256": sha256_file(report)},
        "note": "kernel times are GPU execution only; NVTX ranges are host wall time per tile "
        "(synchronized), and include the capture's own overhead",
        "triton_kernels": kernels,
        "nvtx_ranges": ranges,
        "fused_gpu_kernel_median_ns_per_tile": sum(k["median_ns"] for k in kernels.values()),
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result["triton_kernels"], indent=1))


if __name__ == "__main__":
    main()
