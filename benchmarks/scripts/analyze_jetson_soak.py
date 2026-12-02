# Copied from basal-omni-inference-opt benchmarks/scripts/analyze_jetson_soak.py (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.  # noqa: E501
"""S4: check a `bench_jetson.py --mode soak` record against the pre-declared soak thresholds.

The definitions below were fixed before the soak ran (S4 spec, pre-declared limits). Times are
seconds from the start of the timed loop. Only tegrastats samples inside the timed loop are used.

1. Clock and throttling.
   - A sample is busy when GPU load is >= 50%.
   - Every busy sample's GPU clock must equal the power mode's cap: the GPU devfreq `max_freq`,
     read before the run.
   - The soctherm over-current event counters must not change between the start and the end.
   Load and clock come from the bench's 0.2 s sysfs series (`gpu.0/load`, devfreq `cur_freq`),
   because tegrastats on JetPack 6.2 prints no GPU clock without root. Temperature and input
   power come from tegrastats (1 s).
2. Memory.
   - Used memory is MemTotal - MemAvailable, from the bench's /proc/meminfo series.
   - The least-squares slope over minutes 2 to the end must be <= 1 MB/min.
   - Growth (mean of the last minute minus mean of minute 2, i.e. 120-180 s) must be <= 30 MB.
3. Tail latency.
   - p99 of the requests started in the last 5 minutes must be within 10% of the p99 of those
     started in the first 5 minutes.

A below-cap diagnostic (where below-cap busy samples fall relative to request starts) is reported
without changing any verdict. Runs on the Jetson (numpy only). Writes the result next to the soak
record.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eo_triage.edge.board import require_jetson, run, tegrastats
from eo_triage.provenance import command_line, sha256_file

BUSY_LOAD_PERCENT = 50
SLOPE_MB_PER_MIN = 1.0
GROWTH_MB = 30.0
P99_DRIFT = 0.10
WINDOW_S = 300.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soak", required=True, type=Path, help="bench_jetson.py soak record")
    parser.add_argument("--artifact", required=True, type=Path)
    args = parser.parse_args()
    require_jetson()
    soak = json.loads(args.soak.read_text())
    if soak["mode"] != "soak":
        raise ValueError(f"{args.soak} is not a soak record")
    wall = float(soak["wall_seconds"])
    log = Path(soak["tegrastats_log"]["path"]).expanduser()
    if sha256_file(log) != soak["tegrastats_log"]["sha256"]:
        raise ValueError("tegrastats log does not match the soak record")

    samples = [
        s for s in tegrastats(log, float(soak["tegrastats_start_offset_s"])) if 0 <= s["t"] <= wall
    ]
    cap_mhz = soak["throttle_before"]["gpu_max_freq_hz"] / 1e6
    gpu = np.asarray(soak["gpu_series"], dtype=float)
    gpu = gpu[(gpu[:, 0] >= 0) & (gpu[:, 0] <= wall)]
    busy = gpu[gpu[:, 2] >= BUSY_LOAD_PERCENT * 10]
    below = busy[busy[:, 1] < cap_mhz]
    oc_steps = np.flatnonzero(np.diff(gpu[:, 3]) > 0)
    oc_before = soak["throttle_before"]["oc_event_counts"]
    oc_after = soak["throttle_after"]["oc_event_counts"]
    clock_ok = busy.shape[0] > 0 and below.shape[0] == 0 and oc_before == oc_after
    # Diagnostic only (does not change the verdict): where below-cap busy samples fall relative
    # to request starts, and whether a new OC event lands in the same sample. A paced soak lets
    # the frequency governor lower the clock between requests; it ramps up as a request starts.
    starts = np.sort(np.asarray(soak["requests"], dtype=float)[:, 0])
    after_start = (
        below[:, 0] - starts[np.maximum(np.searchsorted(starts, below[:, 0], "right") - 1, 0)]
    )
    oc_times = gpu[oc_steps + 1, 0]

    total_kb = int(soak["memory_kb"]["idle_before_load"]["MemTotal"])
    series = np.asarray(soak["memory_series_kb"], dtype=float)
    t, used_mb = series[:, 0], (total_kb - series[:, 1]) / 1024.0
    fit = (t >= 120.0) & (t <= wall)
    slope_mb_per_min = float(np.polyfit(t[fit] / 60.0, used_mb[fit], 1)[0])
    minute2 = (t >= 120.0) & (t < 180.0)
    last_minute = (t >= wall - 60.0) & (t <= wall)
    growth_mb = float(np.mean(used_mb[last_minute]) - np.mean(used_mb[minute2]))
    memory_ok = slope_mb_per_min <= SLOPE_MB_PER_MIN and growth_mb <= GROWTH_MB

    requests = np.asarray(soak["requests"], dtype=float)
    first = requests[requests[:, 0] < WINDOW_S, 1]
    last = requests[requests[:, 0] >= wall - WINDOW_S, 1]
    p99_first, p99_last = float(np.percentile(first, 99)), float(np.percentile(last, 99))
    drift = (p99_last - p99_first) / p99_first
    latency_ok = abs(drift) <= P99_DRIFT

    record: dict[str, Any] = {
        "schema_version": "1.0",
        "gate": "S4",
        "platform": "jetson_edge_verified",
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "soak_record": {"path": str(args.soak), "sha256": sha256_file(args.soak)},
        "soak_git_commit": soak["git_commit"],
        "power": soak["power"],
        "batch_size": soak["batch_size"],
        "image_path": soak.get("image_path"),
        "wall_seconds": wall,
        "timed_requests": soak["timed_requests"],
        "sustained_decisions_per_second": soak["decisions_per_second"],
        "thresholds": {
            "busy_gpu_load_percent": BUSY_LOAD_PERCENT,
            "memory_slope_mb_per_min": SLOPE_MB_PER_MIN,
            "memory_growth_mb": GROWTH_MB,
            "p99_drift": P99_DRIFT,
            "window_seconds": WINDOW_S,
        },
        "clock": {
            "gpu_cap_mhz": cap_mhz,
            "gpu_samples_in_loop": int(gpu.shape[0]),
            "busy_samples": int(busy.shape[0]),
            "busy_samples_below_cap": int(below.shape[0]),
            "min_busy_gpu_mhz": float(busy[:, 1].min()) if busy.size else None,
            "gpu_load_mean_percent": float(gpu[:, 2].mean() / 10),
            "oc_event_counts_before": oc_before,
            "oc_event_counts_after": oc_after,
            "oc_events_in_loop": int(gpu[-1, 3] - gpu[0, 3]),
            "seconds_with_new_oc_events": int(len({int(gpu[k + 1, 0]) for k in oc_steps})),
            "tegrastats_samples_in_loop": len(samples),
            "tj_max_c": max((s["tj_c"] for s in samples if "tj_c" in s), default=None),
            "vdd_in_mean_mw": float(np.mean([s["vdd_in_mw"] for s in samples if "vdd_in_mw" in s]))
            if any("vdd_in_mw" in s for s in samples)
            else None,
            "passed": clock_ok,
            "below_cap_diagnostic": {
                "seconds_after_request_start_median": float(np.median(after_start))
                if below.size
                else None,
                "share_within_0_2_s_of_request_start": float(np.mean(after_start < 0.2))
                if below.size
                else None,
                "with_new_oc_event_in_same_sample": int(np.isin(below[:, 0], oc_times).sum()),
            },
        },
        "memory": {
            "used_mb_minute2_mean": float(np.mean(used_mb[minute2])),
            "used_mb_last_minute_mean": float(np.mean(used_mb[last_minute])),
            "used_mb_max": float(np.max(used_mb[t >= 0])),
            "slope_mb_per_min": slope_mb_per_min,
            "growth_mb": growth_mb,
            "passed": memory_ok,
        },
        "latency": {
            "first_window_requests": int(first.size),
            "last_window_requests": int(last.size),
            "p99_first_ms": p99_first,
            "p99_last_ms": p99_last,
            "p99_drift": drift,
            "p50_first_ms": float(np.percentile(first, 50)),
            "p50_last_ms": float(np.percentile(last, 50)),
            "passed": latency_ok,
        },
        "passed": clock_ok and memory_ok and latency_ok,
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("clock", "memory", "latency", "passed")}, indent=1))


if __name__ == "__main__":
    main()
