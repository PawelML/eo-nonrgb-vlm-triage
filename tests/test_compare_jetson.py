"""Parity metrics of the Jetson comparison on a tiny synthetic example (CPU only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("compare_jetson", SCRIPTS / "compare_jetson.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compare = _load()

REFERENCE = np.array(
    [
        [-0.2, -1.5, -2.0],  # argmax 0
        [-1.0, -0.3, -2.5],  # argmax 1
        [-0.9, -1.1, -0.4],  # argmax 2
        [-1.8, -0.6, -1.2],  # argmax 1
    ]
)


def test_identical_scores_have_no_flips_and_no_divergence() -> None:
    result = compare.compare_scores(REFERENCE, REFERENCE)
    assert result["decisions"] == 4
    assert result["top1_flips"] == 0 and result["top1_flip_rate"] == 0.0
    assert result["kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert result["kl_p99"] == pytest.approx(0.0, abs=1e-12)
    assert result["largest_centred_difference"] == pytest.approx(0.0, abs=1e-12)


def test_per_tile_constant_shift_changes_nothing() -> None:
    shift = np.array([[5.0], [-3.0], [0.0], [100.0]])
    result = compare.compare_scores(REFERENCE, REFERENCE + shift)
    assert result["top1_flips"] == 0
    assert result["kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert result["largest_centred_difference"] == pytest.approx(0.0, abs=1e-12)


def test_a_changed_top_option_is_a_flip() -> None:
    candidate = REFERENCE.copy()
    candidate[0] = [-2.0, -0.1, -2.5]  # argmax moves from 0 to 1
    result = compare.compare_scores(REFERENCE, candidate)
    assert result["top1_flips"] == 1
    assert result["top1_flip_rate"] == pytest.approx(0.25)
    assert result["kl_mean"] > 0.0
    assert result["largest_centred_difference"] > 0.0
