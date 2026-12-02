# Copied from basal-omni-inference-opt tests/test_jetson_soak_parse.py (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.  # noqa: E501
"""Tegrastats parsing for the soak analysis, on lines in the format this board prints."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

SCRIPTS = Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"


def load() -> ModuleType:
    path = SCRIPTS / "analyze_jetson_soak.py"
    spec = importlib.util.spec_from_file_location("analyze_jetson_soak", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


LINES = [
    "12-01-2026 14:00:00 RAM 9123/15655MB (lfb 2x4MB) SWAP 0/7827MB (cached 0MB) "
    "CPU [12%@1984,5%@1984] EMC_FREQ 0%@3199 GR3D_FREQ 97%@[1173] VIC_FREQ 0%@115 "
    "cpu@50.1C soc2@48.2C tj@52.4C VDD_IN 21456mW/20000mW VDD_CPU_GPU_CV 9000mW/8000mW",
    "not a sample line",
    "12-01-2026 14:00:02 RAM 9125/15655MB GR3D_FREQ 3%@918 tj@51C",
    # JetPack 6.2 without root: no GPU clock after the load.
    "12-01-2026 14:00:03 RAM 12525/15656MB (lfb 13x2MB) SWAP 1433/7828MB (cached 1MB) "
    "CPU [4%@1267,4%@1267] GR3D_FREQ 99% cv0@75.25C cpu@81.218C tj@81.2C VDD_IN 19876mW/9000mW",
]


def test_tegrastats_parse(tmp_path: Path) -> None:
    soak = load()
    log = tmp_path / "t.log"
    log.write_text("\n".join(LINES) + "\n")
    rows = soak.tegrastats(log, offset=-5.0)
    assert len(rows) == 3
    assert rows[0] == {
        "t": -5.0,
        "gpu_load": 97.0,
        "gpu_mhz": 1173.0,
        "ram_mb": 9123.0,
        "tj_c": 52.4,
        "vdd_in_mw": 21456.0,
    }
    assert rows[1]["t"] == -3.0 and rows[1]["gpu_mhz"] == 918.0 and "vdd_in_mw" not in rows[1]
    assert rows[2] == {
        "t": -2.0,
        "gpu_load": 99.0,
        "ram_mb": 12525.0,
        "tj_c": 81.2,
        "vdd_in_mw": 19876.0,
    }
