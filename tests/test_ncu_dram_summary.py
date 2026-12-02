"""The ncu CSV summary of the tile-prep DRAM workload: parsing, unit conversion, per-range sums.

The script lives in `profiling/`, which is not a package, so it is loaded from its path. CPU only.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _load_summary() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "profiling" / "ncu_dram_summary.py"
    spec = importlib.util.spec_from_file_location("ncu_dram_summary", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summary = _load_summary()
NVTX = "thread Domain:Push/Pop_Range:PL_Type:PL_Value:CLR_Type:Color:Msg_Type:Msg"
HEADER = f"ID,Kernel Name,Metric Name,Metric Unit,Metric Value,{NVTX}"


def _log(*rows: str) -> list[str]:
    """A synthetic ncu log: a preamble line, the header, then the given rows."""
    return ["==PROF== Connected to process 1", HEADER, *rows]


def test_units_and_per_range_sums() -> None:
    lines = _log(
        "1,_k1,dram__bytes_read.sum,Kbyte,2,unfused_torch",
        "1,_k1,gpu__time_duration.sum,usecond,3,unfused_torch",
        "2,_composite,dram__bytes_write.sum,byte,512,fused_composite",
        "3,_horizontal,dram__bytes_read.sum,Kbyte,1.5,fused_image_prep",
    )
    rows = summary.read_rows(lines)
    assert len(rows) == 4
    result = summary.summarise(rows, tiles=1)

    unfused = result["unfused_torch"]
    assert unfused["kernel_launches"] == 1
    assert unfused["dram_read_bytes"] == 2000.0  # Kbyte is 1000 bytes
    assert unfused["gpu_time_ns"] == 3000.0  # usecond is 1000 ns
    assert result["fused_composite"]["dram_write_bytes"] == 512.0
    assert result["fused_composite"]["kernel_launches"] == 1
    assert result["fused_image_prep"]["dram_read_bytes"] == 1500.0
    fused_total = 512.0 + 1500.0
    assert result["unfused_over_fused_dram_bytes"] == pytest.approx(2000.0 / fused_total)


def test_skips_n_a_and_divides_by_tiles() -> None:
    lines = _log(
        "1,_composite,dram__bytes_read.sum,byte,n/a,fused_composite",
        "1,_composite,dram__bytes_write.sum,byte,1000,fused_composite",
        "2,_composite,dram__bytes_write.sum,byte,1000,fused_composite",
        "3,_horizontal,dram__bytes_read.sum,byte,4000,fused_image_prep",
        "4,_vertical,dram__bytes_read.sum,byte,,fused_image_prep",
        "5,elementwise,dram__bytes_read.sum,byte,8000,other_range",
    )
    rows = summary.read_rows(lines)
    result = summary.summarise(rows, tiles=2)
    composite = result["fused_composite"]
    assert composite["dram_read_bytes"] == 0.0
    assert composite["dram_write_bytes"] == 2000.0
    assert composite["per_tile"]["dram_write_bytes"] == 1000.0
    assert composite["kernel_launches"] == 2
    assert result["fused_image_prep"]["kernel_launches"] == 2
    assert result["fused_image_prep"]["dram_read_bytes"] == 4000.0


def test_rejects_unknown_unit_and_wrong_tile_count() -> None:
    rows = summary.read_rows(_log("1,_k,dram__bytes_read.sum,Furlong,2,unfused_torch"))
    with pytest.raises(ValueError, match="unsupported unit"):
        summary.summarise(rows, tiles=1)

    rows = summary.read_rows(_log("1,_c,dram__bytes_write.sum,byte,8,fused_composite"))
    with pytest.raises(ValueError, match="one kernel per measured tile"):
        summary.summarise(rows, tiles=2)
