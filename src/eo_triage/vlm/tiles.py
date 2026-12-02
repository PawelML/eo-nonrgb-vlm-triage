"""Locked split records, served tile images and runtime versions, shared by the GPU scripts.

`load_split` and `tile_png` are the S0/S1 runner's own functions (`run_vlm_zero_shot.py`), moved
here unchanged so the S2 runners in other environments read tiles identically.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from eo_triage.data import sar
from eo_triage.provenance import sha256_file


def load_split(root: Path, lock: dict[str, Any], split: str) -> list[dict[str, Any]]:
    """Records of one split, verified against the lockfile's hash and count."""
    path = root / f"{split}.jsonl"
    if sha256_file(path) != lock["splits"][split]["records_sha256"]:
        raise ValueError(f"{path} does not match the lockfile")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(records) != lock["splits"][split]["count"]:
        raise ValueError(f"{split}: record count differs from the lockfile")
    return records


def load_linear(root: Path, record: dict[str, Any]) -> Any:
    """The linear two-band tile of a record, verified against its locked SHA-256."""
    data = (root / record["tile_relpath"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["file_sha256"]:
        raise ValueError(f"{record['sample_id']}: tile does not match its locked SHA-256")
    return np.load(io.BytesIO(data), allow_pickle=False)


def tile_png(root: Path, record: dict[str, Any]) -> bytes:
    """The served image: false colour of the verified linear tile, PNG-encoded."""
    return sar.png_bytes(sar.false_color(load_linear(root, record)))


def runtime_versions(packages: tuple[str, ...]) -> dict[str, Any]:
    """Live GPU, driver, CUDA, PyTorch and package versions (Rule 4)."""
    import torch

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    name, driver = (part.strip() for part in smi.splitlines()[0].split(","))
    out: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "nvidia_smi_gpu": name,
        "driver": driver,
        "cuda_runtime": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
    }
    for package in packages:
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            out[package] = None
    return out
