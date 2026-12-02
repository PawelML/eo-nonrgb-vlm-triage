# Copied from basal-omni-inference-opt benchmarks/scripts/run_jetson.py and bench_jetson.py (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.  # noqa: E501
"""Board-side helpers for Gate S4 (Jetson Orin NX 16 GB): runs only on the physical board.

Python 3.10, stdlib and numpy only. Holds the 40W power-mode guard, the hardware record, the
platform guard, the VDD_IN power rail (INA3221 over sysfs) with its energy integral, the
junction temperature, and the tegrastats parser shared by the soak and memory scripts.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.platform import check_platform

ARTIFACTS = Path("artifacts/s4")
VOCAB_RECORD = ARTIFACTS / "vocab_map.json"
INPUTS_RECORD = ARTIFACTS / "jetson_inputs.json"
EXPORT_RECORD = ARTIFACTS / "w4a16_export.json"
REPACK_RECORD = ARTIFACTS / "w4a16_repack_autogptq.json"
TENSORRT_EDGELLM = "0.10.0 + patches/trt-edgellm-0.10.0"
# The only power mode S4 runs in: `nvpmodel -q` must report name and id exactly.
POWER_MODE = ("40W", "4")
DEVICE_TREE_MODEL = Path("/proc/device-tree/model")
INA3221_DRIVER = Path("/sys/bus/i2c/drivers/ina3221")
THERMAL_ZONES = Path("/sys/class/thermal")


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def plugin_env(runtime: Path) -> dict[str, str]:
    """Environment for the runtime's tools: its plugin library is found only via this variable
    (the default is a path relative to the working directory)."""
    env = dict(os.environ)
    env["EDGELLM_PLUGIN_PATH"] = str((runtime / "libNvInfer_edgellm_plugin.so").resolve())
    return env


RUNTIME_BINARIES = (
    "examples/llm/llm_inference",
    "examples/llm/llm_build",
    "examples/multimodal/visual_build",
    "libNvInfer_edgellm_plugin.so",
    "pybind/_edgellm_runtime.cpython-310-aarch64-linux-gnu.so",
)


def runtime_binaries(runtime: Path) -> dict[str, str]:
    """SHA-256 of the runtime's binaries (symlinks resolved), keyed by path in the build dir."""
    from eo_triage.provenance import sha256_file

    return {name: sha256_file((runtime / name).resolve()) for name in RUNTIME_BINARIES}


def power_mode() -> dict[str, str]:
    """`nvpmodel -q` must report 40W, mode 4 (never MAXN_SUPER); refuse anything else."""
    lines = [line.strip() for line in run(["nvpmodel", "-q"]).splitlines() if line.strip()]
    name = next(
        (line.split(":", 1)[1].strip() for line in lines if line.startswith("NV Power Mode")),
        None,
    )
    if name is None:
        raise RuntimeError("nvpmodel -q printed no 'NV Power Mode' line")
    mode = lines[-1]
    if (name, mode) != POWER_MODE:
        raise RuntimeError(
            f"power mode is {name} (id {mode}); S4 runs only in 40W (id 4), never MAXN_SUPER"
        )
    return {"nvpmodel": name, "nvpmodel_id": mode}


def device_tree_model() -> str:
    return DEVICE_TREE_MODEL.read_bytes().rstrip(b"\x00").decode(errors="replace").strip()


def require_jetson() -> None:
    """Refuse to run unless this is an ARM64 machine whose device-tree model names an Orin.

    Works without torch: the device-tree model string is the GPU name check's input.
    """
    check_platform("jetson_edge_verified", machine=platform.machine(), gpu_name=device_tree_model())


def board() -> dict[str, Any]:
    release = Path("/etc/nv_tegra_release").read_text().splitlines()[0]
    cuda = json.loads(Path("/usr/local/cuda/version.json").read_text())["cuda"]["version"]
    trt = run(["dpkg-query", "-W", "-f", "${Version}", "libnvinfer10"])
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    total = next(line for line in meminfo if line.startswith("MemTotal"))
    return {
        "soc": "Jetson Orin NX 16 GB (SM 8.7)",
        "device_tree_model": device_tree_model(),
        "l4t": release,
        "jetpack": "6.2",
        "cuda": cuda,
        "tensorrt": trt,
        "mem_total": total.split(":", 1)[1].strip(),
        "machine": platform.machine(),
        "kernel": platform.release(),
    }


# --- VDD_IN power rail (INA3221 hwmon channel, Orin NX dev kit and reComputer carrier) -----------


@dataclass(frozen=True)
class VddInRail:
    """The hwmon directory of the INA3221 and the channel whose label is VDD_IN."""

    hwmon: Path
    channel: int

    @property
    def voltage_file(self) -> Path:
        return self.hwmon / f"in{self.channel}_input"

    @property
    def current_file(self) -> Path:
        return self.hwmon / f"curr{self.channel}_input"


_LABEL = re.compile(r"in(\d+)_label$")


def find_vdd_in(root: Path = INA3221_DRIVER) -> VddInRail:
    """The single INA3221 channel labelled VDD_IN under the driver's sysfs tree."""
    found: list[VddInRail] = []
    for label in sorted(root.glob("*/hwmon/hwmon*/in*_label")):
        match = _LABEL.search(label.name)
        if match is None or label.read_text().strip() != "VDD_IN":
            continue
        found.append(VddInRail(label.parent, int(match.group(1))))
    if len(found) != 1:
        raise RuntimeError(f"expected one VDD_IN rail under {root}, found {len(found)}")
    return found[0]


def read_vdd_in_mw(rail: VddInRail) -> float:
    """VDD_IN power in mW: voltage (mV) times current (mA), divided by 1000."""
    millivolts = int(rail.voltage_file.read_text())
    milliamps = int(rail.current_file.read_text())
    return millivolts * milliamps / 1000.0


def junction_temp_c(root: Path = THERMAL_ZONES) -> float:
    """Junction (tj-thermal) temperature in degrees C from the thermal zone of that type."""
    for zone in sorted(root.glob("thermal_zone*")):
        if (zone / "type").read_text().strip() == "tj-thermal":
            return int((zone / "temp").read_text()) / 1000.0
    raise RuntimeError(f"no tj-thermal zone under {root}")


def energy_joules(
    times_s: npt.ArrayLike, power_mw: npt.ArrayLike, start_s: float, end_s: float
) -> float:
    """Energy in J over [start_s, end_s]: trapezoidal integral of power (mW) against time (s).

    Power is interpolated linearly at both window edges; the samples inside the window are used
    as they are. Raises if the times are not sorted, the window is empty or not covered by the
    samples (no extrapolation), or fewer than two samples fall inside the window.
    """
    t = np.asarray(times_s, dtype=np.float64)
    p = np.asarray(power_mw, dtype=np.float64)
    if t.ndim != 1 or t.shape != p.shape:
        raise ValueError("times and power must be one-dimensional sequences of equal length")
    if t.size < 2:
        raise ValueError("need at least two power samples")
    if bool(np.any(np.diff(t) < 0)):
        raise ValueError("sample times must be non-decreasing")
    if not end_s > start_s:
        raise ValueError(f"window must have end > start, got [{start_s}, {end_s}]")
    if start_s < t[0] or end_s > t[-1]:
        raise ValueError(f"window [{start_s}, {end_s}] is not covered by samples [{t[0]}, {t[-1]}]")
    inside = (t >= start_s) & (t <= end_s)
    if int(np.count_nonzero(inside)) < 2:
        raise ValueError(f"fewer than two samples inside the window [{start_s}, {end_s}]")
    interior = (t > start_s) & (t < end_s)
    xs = np.concatenate(([start_s], t[interior], [end_s]))
    ys = np.concatenate(([np.interp(start_s, t, p)], p[interior], [np.interp(end_s, t, p)]))
    return float(np.sum(np.diff(xs) * (ys[:-1] + ys[1:]) / 2.0) / 1000.0)


# --- tegrastats ----------------------------------------------------------------------------------

TEGRA_STAMP = re.compile(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)")
TEGRA_GR3D = re.compile(r"GR3D_FREQ (\d+)%(?:@\[?(\d+))?")
TEGRA_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
TEGRA_TJ = re.compile(r"tj@([\d.]+)C")
TEGRA_VDD_IN = re.compile(r"VDD_IN (\d+)mW")


def tegrastats(path: Path, offset: float) -> list[dict[str, float]]:
    """Parsed tegrastats samples with `t` relative to the timed loop's start (`offset` + seconds
    since the first sample)."""
    rows: list[dict[str, float]] = []
    first: datetime | None = None
    for line in path.read_text().splitlines():
        stamp, gr3d = TEGRA_STAMP.match(line), TEGRA_GR3D.search(line)
        if stamp is None or gr3d is None:
            continue
        when = datetime.strptime(stamp.group(1), "%m-%d-%Y %H:%M:%S")
        first = first or when
        row = {"t": offset + (when - first).total_seconds(), "gpu_load": float(gr3d.group(1))}
        if gr3d.group(2) is not None:
            row["gpu_mhz"] = float(gr3d.group(2))
        for key, pattern in (
            ("ram_mb", TEGRA_RAM),
            ("tj_c", TEGRA_TJ),
            ("vdd_in_mw", TEGRA_VDD_IN),
        ):
            match = pattern.search(line)
            if match is not None:
                row[key] = float(match.group(1))
        rows.append(row)
    return rows
