# Copied from basal-omni-inference-opt benchmarks/scripts/bench_jetson.py (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.  # noqa: E501
"""S4: Rule-1 latency, energy, memory and paced soak runs on the physical Jetson.

Each timed unit is one `LLMRuntime.handle_request` call: B decisions (B = 1 or 4), one prefill
each, one generated token, and the log-probabilities of every option code copied back to the
host. The call ends with `cudaStreamSynchronize` on the runtime's stream before returning, so
host wall time around it is synchronized GPU time (Rule 1). Images are decoded once before
timing (PNG decode is not part of a decision); everything after that is inside the timed call:
image upload, vision encoder, prefill, readout.

Decisions are the first `--pool` (default 100) frozen `cal_fit` inputs, in order, cycled. No
labels are read. Their decoded images stay in pinned host memory for the whole run; the record
gives those bytes so the model's own footprint can be separated from them.

Energy: a background thread samples the VDD_IN rail (INA3221, sysfs) every 0.1 s for the whole
run. The idle power is the mean over `--idle-seconds` (default 30) before the engines load. In
both modes the energy of the timed loop (first timed request start to last timed request end) is
integrated with `energy_joules`, giving joules per tile and the net figure above idle.

Preconditions (S4 pre-declared limits): before the idle window the load average must be below
1.5 and the junction temperature at most 62 C; `--skip-idle-check` is for scratch runs only and
is recorded in the artifact.

`--zero-copy` sets `EDGELLM_ZERO_COPY_IMAGES=1` (runtime patch 0004): the normalize kernel reads
each pre-sized image from the pinned host buffer instead of a device copy.

`--mode latency` runs >= 20 warmup and >= 200 timed requests. `--mode soak` runs for `--seconds`,
back to back, or with `--rate R` paced at R decisions/s: request k starts at t0 + k * B / R (or at
once if the previous one ran late), so the GPU idles between requests. Both run
`tegrastats --interval 1000` and sample `/proc/meminfo` and the GPU devfreq clock, load and
over-current counters every 200 ms, with an idle baseline taken before the engines load. Runs
only on the Jetson in 40W mode.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eo_triage.edge.board import (
    EXPORT_RECORD,
    INPUTS_RECORD,
    TENSORRT_EDGELLM,
    VOCAB_RECORD,
    VddInRail,
    board,
    energy_joules,
    find_vdd_in,
    junction_temp_c,
    plugin_env,
    power_mode,
    read_vdd_in_mw,
    require_jetson,
    run,
    runtime_binaries,
)
from eo_triage.provenance import command_line, portable, sha256_file

MEMINFO_KEYS = ("MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached", "NvMapMemUsed")
GPU_DEVFREQ = Path("/sys/class/devfreq/17000000.gpu")
GPU_LOAD = Path("/sys/devices/platform/gpu.0/load")  # per mille, 0-1000
OC_EVENTS = Path("/sys/devices/platform/soctherm-oc-event")
HWMON = Path("/sys/class/hwmon")
LOADAVG_MAX = 1.5
JUNCTION_MAX_C = 62.0
POWER_PERIOD_S = 0.1


def meminfo() -> dict[str, int]:
    """Selected /proc/meminfo fields in kB."""
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in MEMINFO_KEYS:
            out[key] = int(value.split()[0])
    return out


def oc_counters() -> dict[str, int]:
    """soctherm over-current event counters (each event is a hardware throttle when enabled)."""
    return {
        p.name: int(p.read_text().strip())
        for p in sorted(OC_EVENTS.glob("hwmon/hwmon*/oc*_event_cnt"))
    }


def gpu_state() -> tuple[int, int, int]:
    """(GPU devfreq clock in MHz, GPU load in per mille, total over-current events)."""
    clock = int((GPU_DEVFREQ / "cur_freq").read_text()) // 1_000_000
    load = int(GPU_LOAD.read_text())
    return clock, load, sum(oc_counters().values())


class MemorySampler(threading.Thread):
    """Samples /proc/meminfo and the GPU clock, load and OC counters every `period` seconds.

    tegrastats on JetPack 6.2 prints no GPU clock without root, so the clock comes from devfreq.
    """

    def __init__(self, period: float) -> None:
        super().__init__(daemon=True)
        self.period = period
        self.samples: list[tuple[float, dict[str, int]]] = []
        self.gpu: list[tuple[float, int, int, int]] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            now = time.monotonic()
            self.samples.append((now, meminfo()))
            self.gpu.append((now, *gpu_state()))
            self._stop_event.wait(self.period)

    def stop(self) -> None:
        self._stop_event.set()
        self.join()


class PowerSampler(threading.Thread):
    """VDD_IN power in mW every `period` seconds, from its start until `stop()`.

    `ready` is set after the first sample. `stop()` takes one final sample, so the end of any
    window inside the run is covered by samples. A read error is raised by `stop()`.
    """

    def __init__(self, rail: VddInRail, period: float) -> None:
        super().__init__(daemon=True)
        self.rail = rail
        self.period = period
        self.samples: list[tuple[float, float]] = []
        self.ready = threading.Event()
        self.error: Exception | None = None
        self._stop_event = threading.Event()

    def _sample(self) -> None:
        self.samples.append((time.monotonic(), read_vdd_in_mw(self.rail)))

    def run(self) -> None:
        try:
            self._sample()
            self.ready.set()
            while not self._stop_event.wait(self.period):
                self._sample()
            self._sample()
        except Exception as error:
            self.error = error
        finally:
            self.ready.set()

    def stop(self) -> None:
        self._stop_event.set()
        self.join()
        if self.error is not None:
            raise RuntimeError("VDD_IN sampling failed") from self.error


def throttle_state() -> dict[str, Any]:
    """GPU clock limits (the power mode's cap) and the soctherm over-current event counters."""
    return {
        "gpu_max_freq_hz": int((GPU_DEVFREQ / "max_freq").read_text()),
        "gpu_min_freq_hz": int((GPU_DEVFREQ / "min_freq").read_text()),
        "oc_event_counts": oc_counters(),
    }


def fan_state() -> dict[str, int | None]:
    """Fan PWM duty (0-255) and tachometer rpm; rpm 0 at a non-zero duty means no fan turns."""
    names = {h.joinpath("name").read_text().strip(): h for h in HWMON.glob("hwmon*")}

    def read(name: str, field: str) -> int | None:
        path = names[name] / field if name in names else None
        return int(path.read_text()) if path is not None and path.exists() else None

    return {"pwm": read("pwmfan", "pwm1"), "rpm": read("pwm_tach", "rpm")}


def board_state() -> dict[str, Any]:
    """Load and the busiest processes, to show the board was otherwise idle; fan state."""
    top = run(["ps", "-eo", "pid,pcpu,pmem,comm", "--sort=-pcpu"]).splitlines()[:8]
    return {
        "loadavg": Path("/proc/loadavg").read_text().split()[:3],
        "top_processes": top,
        "fan": fan_state(),
    }


def percentiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values)
    return {
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "mean": float(np.mean(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="frozen inputs directory")
    parser.add_argument("--runtime", required=True, type=Path, help="Edge-LLM build directory")
    parser.add_argument("--engines", required=True, type=Path, help="engine root (llm/, visual/)")
    parser.add_argument("--batch-size", type=int, default=1, choices=(1, 4))
    parser.add_argument("--mode", choices=("latency", "soak"), default="latency")
    parser.add_argument("--pool", type=int, default=100, help="decisions cycled (multiple of 4)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200, help="timed requests (latency)")
    parser.add_argument("--seconds", type=float, default=1800.0, help="soak duration")
    parser.add_argument(
        "--rate", type=float, default=None, help="soak pace in decisions/s (default: back to back)"
    )
    parser.add_argument(
        "--idle-seconds", type=float, default=30.0, help="idle power window before the load"
    )
    parser.add_argument(
        "--skip-idle-check",
        action="store_true",
        help="scratch runs only: do not refuse a busy or hot board (recorded in the artifact)",
    )
    parser.add_argument(
        "--zero-copy", action="store_true", help="copy-free image path (patch 0004)"
    )
    parser.add_argument(
        "--profile-window",
        action="store_true",
        help="wrap the timed loop in cuProfilerStart/Stop (nsys --capture-range=cudaProfilerApi)",
    )
    parser.add_argument("--tegrastats", required=True, type=Path, help="tegrastats log to write")
    parser.add_argument("--artifact", required=True, type=Path)
    args = parser.parse_args()
    require_jetson()
    if args.warmup < 20 or (args.mode == "latency" and args.runs < 200):
        raise SystemExit("Rule 1 needs >= 20 warmup and >= 200 timed requests")
    if args.rate is not None and (args.mode != "soak" or args.rate <= 0):
        raise SystemExit("--rate needs --mode soak and a positive rate")
    if args.idle_seconds < 2:
        raise SystemExit("--idle-seconds must be at least 2 (the idle power needs samples)")
    mode = power_mode()
    state_before = board_state()
    throttle_before = throttle_state()
    junction = junction_temp_c()
    loadavg = float(state_before["loadavg"][0])
    idle_ok = loadavg < LOADAVG_MAX and junction <= JUNCTION_MAX_C
    if not idle_ok and not args.skip_idle_check:
        raise SystemExit(
            f"board is not idle: load average {loadavg:.2f} (need < {LOADAVG_MAX}), "
            f"junction {junction:.1f} C (need <= {JUNCTION_MAX_C})"
        )
    preconditions = {
        "loadavg_1min": loadavg,
        "max_loadavg_1min": LOADAVG_MAX,
        "junction_c": junction,
        "max_junction_c": JUNCTION_MAX_C,
        "met": idle_ok,
        "enforced": not args.skip_idle_check,
    }
    codes = json.loads(VOCAB_RECORD.read_text())["code_token_ids"]
    inputs = json.loads(INPUTS_RECORD.read_text())["splits"]["cal_fit"]
    manifest = args.inputs / "cal_fit.jsonl"
    if sha256_file(manifest) != inputs["manifest_sha256"]:
        raise RuntimeError("input manifest does not match its committed record")
    records = [json.loads(line) for line in manifest.read_text().splitlines()][: args.pool]
    if len(records) != args.pool or args.pool % 4:
        raise SystemExit("--pool must be a multiple of 4 and at most the split size")
    image_bytes = sum(r["image_height"] * r["image_width"] * 3 for r in records)
    engines = {
        str(p.relative_to(args.engines)): sha256_file(p)
        for p in sorted(args.engines.rglob("*"))
        if p.is_file() and p.suffix in (".engine", ".json", ".safetensors")
    }
    os.environ["EDGELLM_PLUGIN_PATH"] = plugin_env(args.runtime)["EDGELLM_PLUGIN_PATH"]
    if args.zero_copy:
        os.environ["EDGELLM_ZERO_COPY_IMAGES"] = "1"
    else:
        os.environ.pop("EDGELLM_ZERO_COPY_IMAGES", None)
    sys.path.insert(0, str(args.runtime / "pybind"))
    ellm: Any = importlib.import_module("_edgellm_runtime")

    tegra_log = args.tegrastats
    tegra_log.parent.mkdir(parents=True, exist_ok=True)
    rail = find_vdd_in()
    power = PowerSampler(rail, POWER_PERIOD_S)
    sampler = MemorySampler(0.2)
    t_run0 = time.monotonic()
    power.start()
    power.ready.wait()
    if power.error is not None:
        power.stop()  # re-raises the read error
    try:
        idle_start = time.monotonic()
        time.sleep(args.idle_seconds)
        idle_end = time.monotonic()
        idle = meminfo()
        with tegra_log.open("w") as log:
            t_tegra = time.monotonic()
            tegra = subprocess.Popen(
                ["tegrastats", "--interval", "1000"], stdout=log, stderr=subprocess.STDOUT
            )
            sampler.start()
            try:
                t_load = time.monotonic()
                runtime = ellm.LLMRuntime(str(args.engines / "llm"), str(args.engines))
                load_seconds = time.monotonic() - t_load
                loaded = meminfo()

                def make(batch: list[dict[str, Any]]) -> Any:
                    request = ellm.LLMGenerationRequest()
                    items = []
                    for rec in batch:
                        image = ellm.load_image_from_path(str(args.inputs / rec["image"]))
                        image.do_resize = False
                        item = ellm.Request(
                            [
                                ellm.Message(
                                    "user",
                                    [
                                        ellm.MessageContent("text", rec["text_before_image"]),
                                        ellm.MessageContent("image", ""),
                                        ellm.MessageContent("text", rec["text_after_image"]),
                                    ],
                                )
                            ]
                        )
                        item.image_buffers = [image]
                        items.append(item)
                    request.requests = items
                    request.temperature = 1.0
                    request.top_k = 1
                    request.top_p = 1.0
                    request.max_generate_length = 1
                    request.apply_chat_template = False
                    request.add_generation_prompt = False
                    request.enable_thinking = False
                    request.num_logprobs = len(codes)
                    return request

                b = args.batch_size
                batches = [make(records[i : i + b]) for i in range(0, len(records) - b + 1, b)]
                expected_tokens = [
                    [r["input_tokens"] for r in records[i : i + b]]
                    for i in range(0, len(records) - b + 1, b)
                ]

                def check(response: Any, index: int) -> None:
                    if list(response.prompt_token_counts) != expected_tokens[index]:
                        raise RuntimeError(
                            f"batch {index}: prompt tokens {list(response.prompt_token_counts)} "
                            f"!= reference {expected_tokens[index]}"
                        )
                    if len(response.logprobs) != b or any(
                        len(steps) != 1 or len(steps[0]) != len(codes)
                        for steps in response.logprobs
                    ):
                        raise RuntimeError(f"batch {index}: incomplete code log-probabilities")

                def call(index: int) -> tuple[float, float]:
                    start = time.monotonic()
                    response = runtime.handle_request(batches[index % len(batches)])
                    end = time.monotonic()
                    check(response, index % len(batches))
                    return start, end - start

                for i in range(args.warmup):
                    call(i)
                after_warmup = meminfo()
                timings: list[tuple[float, float]] = []
                driver = ctypes.CDLL("libcuda.so.1") if args.profile_window else None
                if driver is not None and driver.cuProfilerStart() != 0:
                    raise RuntimeError("cuProfilerStart failed")
                cpu0 = os.times()
                t0 = time.monotonic()
                i = args.warmup
                if args.mode == "latency":
                    for _ in range(args.runs):
                        timings.append(call(i))
                        i += 1
                else:
                    period = None if args.rate is None else b / args.rate
                    while time.monotonic() - t0 < args.seconds:
                        if period is not None:
                            delay = t0 + len(timings) * period - time.monotonic()
                            if delay > 0:
                                time.sleep(delay)
                        timings.append(call(i))
                        i += 1
                wall = time.monotonic() - t0
                cpu1 = os.times()
                if driver is not None and driver.cuProfilerStop() != 0:
                    raise RuntimeError("cuProfilerStop failed")
            finally:
                sampler.stop()
                tegra.terminate()
                tegra.wait(timeout=10)
    finally:
        power.stop()
    throttle_after = throttle_state()
    if not timings:
        raise RuntimeError("no timed requests ran")

    # Energy: the timed loop (first request start to last request end) and the idle window.
    sample_t = np.asarray([t - t_run0 for t, _ in power.samples], dtype=np.float64)
    sample_mw = np.asarray([mw for _, mw in power.samples], dtype=np.float64)
    idle_j = energy_joules(sample_t, sample_mw, idle_start - t_run0, idle_end - t_run0)
    idle_power_w = idle_j / (idle_end - idle_start)
    loop_start = timings[0][0] - t_run0
    loop_end = timings[-1][0] + timings[-1][1] - t_run0
    loop_j = energy_joules(sample_t, sample_mw, loop_start, loop_end)
    tiles = len(timings) * b
    loop_window = loop_end - loop_start
    energy = {
        "window_s": loop_window,
        "timed_tiles": tiles,
        "joules_total": loop_j,
        "joules_per_tile": loop_j / tiles,
        "net_joules_per_tile_above_idle": (loop_j - idle_power_w * loop_window) / tiles,
        "mean_power_w": loop_j / loop_window,
        "samples": int(np.count_nonzero((sample_t >= loop_start) & (sample_t <= loop_end))),
    }

    latencies_ms = [d * 1000.0 for _, d in timings]
    cpu_user = cpu1.user - cpu0.user
    cpu_system = cpu1.system - cpu0.system
    available = [s["MemAvailable"] for _, s in sampler.samples]
    record = {
        "schema_version": "1.0",
        "gate": "S4",
        "platform": "jetson_edge_verified",
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "hardware": board(),
        "power": mode,
        "preconditions": preconditions,
        "board_state_before": state_before,
        "throttle_before": throttle_before,
        "throttle_after": throttle_after,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "tensorrt_edgellm": TENSORRT_EDGELLM,
            "runtime_dir": portable(str(args.runtime)),
            "runtime_binaries_sha256": runtime_binaries(args.runtime),
        },
        "engines": engines,
        "export_record": str(EXPORT_RECORD),
        "inputs": {
            "split": "cal_fit",
            "manifest_sha256": inputs["manifest_sha256"],
            "decisions_cycled": len(records),
            "pinned_image_bytes": image_bytes,
        },
        "mode": args.mode,
        "target_rate_decisions_per_second": args.rate,
        "image_path": "zero_copy" if args.zero_copy else "device_copy",
        "profile_window": args.profile_window,
        "batch_size": b,
        "concurrency": 1,
        "timing": "host monotonic clock around LLMRuntime.handle_request, which ends with "
        "cudaStreamSynchronize; images pre-decoded; one prefill + code log-probabilities",
        "warmup_requests": args.warmup,
        "timed_requests": len(timings),
        "timed_decisions": len(timings) * b,
        "wall_seconds": wall,
        "latency_ms_per_request": percentiles(latencies_ms),
        "decisions_per_second": len(timings) * b / wall,
        "engine_load_seconds": load_seconds,
        "idle_power_w": idle_power_w,
        "energy": energy,
        "power_sampling": {
            "period_s": POWER_PERIOD_S,
            "rail": {
                "hwmon": portable(str(rail.hwmon)),
                "channel": rail.channel,
                "label": "VDD_IN",
            },
            "idle_seconds": idle_end - idle_start,
            "series_fields": ["t_s", "vdd_in_mw"],
            "series": [
                [round(float(t), 3), round(float(mw), 1)]
                for t, mw in zip(sample_t, sample_mw, strict=True)
            ],
        },
        "process_cpu": {
            "user_seconds": cpu_user,
            "system_seconds": cpu_system,
            "cpu_ms_per_decision": (cpu_user + cpu_system) * 1000.0 / (len(timings) * b),
            "cores_busy_mean": (cpu_user + cpu_system) / wall,
        },
        "memory_kb": {
            "idle_before_load": idle,
            "after_load": loaded,
            "after_warmup": after_warmup,
            "min_available": int(min(available)),
            "peak_used_vs_idle_available": int(idle["MemAvailable"] - min(available)),
            "sample_period_s": 0.2,
            "samples": len(available),
        },
        "tegrastats_log": {"path": portable(str(tegra_log)), "sha256": sha256_file(tegra_log)},
        "requests": [[round(s - t0, 4), round(d * 1000.0, 3)] for s, d in timings],
        "memory_series_kb": [
            [round(t - t0, 2), s["MemAvailable"]] for t, s in sampler.samples[::5]
        ],
        "tegrastats_start_offset_s": round(t_tegra - t0, 3),
        "gpu_series_fields": ["t_s", "devfreq_mhz", "load_permille", "oc_events_total"],
        "gpu_series": [[round(t - t0, 2), mhz, load, oc] for t, mhz, load, oc in sampler.gpu],
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(record, indent=1) + "\n")
    summary = {
        k: record[k]
        for k in (
            "latency_ms_per_request",
            "decisions_per_second",
            "timed_requests",
            "idle_power_w",
            "energy",
            "process_cpu",
            "memory_kb",
        )
    }
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
