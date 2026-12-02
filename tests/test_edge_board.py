"""Board-side helpers of Gate S4 on hand-computed cases and a fake sysfs tree (CPU only)."""

from __future__ import annotations

import importlib.util
import platform
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

from eo_triage.edge import board
from eo_triage.edge.board import (
    energy_joules,
    find_vdd_in,
    junction_temp_c,
    power_mode,
    read_vdd_in_mw,
    require_jetson,
)


def test_energy_constant_power() -> None:
    times = [float(t) for t in range(11)]
    # 2000 mW for 3 s is 6000 mW s, i.e. 6 J.
    assert energy_joules(times, [2000.0] * 11, 2.0, 5.0) == pytest.approx(6.0)


def test_energy_linear_ramp() -> None:
    times = [float(t) for t in range(5)]
    power = [1000.0 * t for t in times]
    # Integral of 1000 t over [1, 3] is 500 (9 - 1) = 4000 mW s = 4 J.
    assert energy_joules(times, power, 1.0, 3.0) == pytest.approx(4.0)
    # Whole range [0, 4]: 500 * 16 = 8000 mW s = 8 J.
    assert energy_joules(times, power, 0.0, 4.0) == pytest.approx(8.0)


def test_energy_window_edges_between_samples() -> None:
    # Power 1000 t mW at t = 0, 1, 2, 3 s. The window [0.5, 2.5] has edges at 500 and 2500 mW
    # (interpolated) and samples at 1 and 2 s inside. Integral: 500 (6.25 - 0.25) = 3000 mW s.
    times = [0.0, 1.0, 2.0, 3.0]
    power = [1000.0 * t for t in times]
    assert energy_joules(times, power, 0.5, 2.5) == pytest.approx(3.0)


def test_energy_rejects_bad_windows_and_samples() -> None:
    with pytest.raises(ValueError, match="fewer than two"):
        energy_joules([0.0, 1.0, 5.0, 6.0], [1.0, 1.0, 1.0, 1.0], 2.0, 4.0)
    with pytest.raises(ValueError, match="not covered"):
        energy_joules([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], -1.0, 2.0)
    with pytest.raises(ValueError, match="non-decreasing"):
        energy_joules([0.0, 2.0, 1.0, 3.0], [1.0, 1.0, 1.0, 1.0], 0.0, 3.0)
    with pytest.raises(ValueError, match="end > start"):
        energy_joules([0.0, 1.0], [1.0, 1.0], 1.0, 1.0)
    with pytest.raises(ValueError, match="at least two"):
        energy_joules([0.0], [1.0], 0.0, 0.0)


def _rail(root: Path, hwmon: str, labels: dict[int, str]) -> Path:
    directory = root / "3-0040" / "hwmon" / hwmon
    directory.mkdir(parents=True)
    for channel, label in labels.items():
        (directory / f"in{channel}_label").write_text(label + "\n")
    return directory


def test_find_and_read_vdd_in(tmp_path: Path) -> None:
    directory = _rail(tmp_path, "hwmon4", {1: "VDD_IN", 2: "VDD_CPU_GPU_CV", 3: "VDD_SOC"})
    (directory / "in1_input").write_text("12000\n")  # mV
    (directory / "curr1_input").write_text("2000\n")  # mA
    rail = find_vdd_in(tmp_path)
    assert rail.hwmon == directory and rail.channel == 1
    assert rail.voltage_file == directory / "in1_input"
    assert rail.current_file == directory / "curr1_input"
    assert read_vdd_in_mw(rail) == pytest.approx(24000.0)  # 12 V x 2 A


def test_vdd_in_must_be_unique(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="found 0"):
        find_vdd_in(tmp_path)
    _rail(tmp_path, "hwmon4", {1: "VDD_IN"})
    _rail(tmp_path, "hwmon5", {1: "VDD_IN"})
    with pytest.raises(RuntimeError, match="found 2"):
        find_vdd_in(tmp_path)


def test_junction_temperature(tmp_path: Path) -> None:
    for index, kind, temp in ((0, "CPU-therm", "48000"), (1, "tj-thermal", "61500")):
        zone = tmp_path / f"thermal_zone{index}"
        zone.mkdir()
        (zone / "type").write_text(kind + "\n")
        (zone / "temp").write_text(temp + "\n")
    assert junction_temp_c(tmp_path) == pytest.approx(61.5)


def test_power_mode_accepts_only_40w(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(board, "run", lambda _command: "NV Power Mode: 40W\n4\n")
    assert power_mode() == {"nvpmodel": "40W", "nvpmodel_id": "4"}
    monkeypatch.setattr(board, "run", lambda _command: "NV Power Mode: MAXN_SUPER\n0\n")
    with pytest.raises(RuntimeError, match="S4"):
        power_mode()


def test_require_jetson_needs_arm64_and_orin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(board, "device_tree_model", lambda: "NVIDIA Jetson Orin NX")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    require_jetson()
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    with pytest.raises(RuntimeError):
        require_jetson()
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(board, "device_tree_model", lambda: "NVIDIA Jetson Xavier NX")
    with pytest.raises(RuntimeError):
        require_jetson()


def _load_bench() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "scripts" / "bench_jetson.py"
    spec = importlib.util.spec_from_file_location("bench_jetson", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_power_sampler_covers_a_window(tmp_path: Path) -> None:
    """A constant 12 W rail: a window inside the run integrates to 12 W x its length."""
    bench = _load_bench()
    directory = _rail(tmp_path, "hwmon4", {1: "VDD_IN"})
    (directory / "in1_input").write_text("12000\n")  # mV
    (directory / "curr1_input").write_text("1000\n")  # mA
    sampler = bench.PowerSampler(find_vdd_in(tmp_path), 0.01)
    t_run0 = time.monotonic()
    sampler.start()
    sampler.ready.wait()
    time.sleep(0.05)
    start = time.monotonic()
    time.sleep(0.05)
    end = time.monotonic()
    sampler.stop()  # takes a final sample, so the window's end is covered
    times = [t - t_run0 for t, _ in sampler.samples]
    power = [mw for _, mw in sampler.samples]
    assert energy_joules(times, power, start - t_run0, end - t_run0) == pytest.approx(
        12.0 * (end - start), rel=1e-9
    )
