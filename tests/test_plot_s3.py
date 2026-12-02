"""Action counts behind the S3 escalation figure, and the reliability binning. CPU only.

The script lives in `benchmarks/scripts/`, which is not a package, so it is loaded from its path.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import numpy.typing as npt
import pytest

from eo_triage.data import taxonomy
from eo_triage.eval import downlink, scoring, two_threshold
from eo_triage.eval.metrics import ece

pytest.importorskip("matplotlib")


def _load_plot() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "scripts" / "plot_s3.py"
    spec = importlib.util.spec_from_file_location("plot_s3", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


plot = _load_plot()
NEVER = math.nextafter(1.0, 2.0)

# Six tiles, K = 3 classes, hazard classes (1, 2), clear class 0.
#   tile  probs             y  p_clear  p_hazard  conf  argmax
#   0     [0.90 0.05 0.05]  0  0.90     0.10      0.90  0
#   1     [0.10 0.85 0.05]  1  0.10     0.90      0.85  1
#   2     [0.20 0.30 0.50]  2  0.20     0.80      0.50  2
#   3     [0.60 0.30 0.10]  0  0.60     0.40      0.60  0
#   4     [0.05 0.45 0.50]  1  0.05     0.95      0.50  2
#   5     [0.30 0.20 0.50]  2  0.30     0.70      0.50  2
PROBS: npt.NDArray[np.float64] = np.array(
    [
        [0.90, 0.05, 0.05],
        [0.10, 0.85, 0.05],
        [0.20, 0.30, 0.50],
        [0.60, 0.30, 0.10],
        [0.05, 0.45, 0.50],
        [0.30, 0.20, 0.50],
    ]
)
LABELS: npt.NDArray[np.int64] = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
CLASS_SIZES = {0: 2, 1: 2, 2: 2}

# Primary rule at tau = 0.55: tiles 2, 4, 5 have confidence 0.50 < 0.55 and are raw; tile 0 and 3
# are confident clear predictions (discard); tile 1 is a confident hazard prediction (alert).
PRIMARY_055 = {
    0: {"discard": 2, "alert": 0, "raw": 0},
    1: {"discard": 0, "alert": 1, "raw": 1},
    2: {"discard": 0, "alert": 0, "raw": 2},
}
# Two-threshold rule at (0.7, 0.6): tile 0 has P(clear) 0.90 >= 0.7 (discard); tile 3 has
# P(clear) 0.60 < 0.7 and P(hazard) 0.40 < 0.6 (raw); every other tile has P(hazard) >= 0.6 (alert).
TWO_070_060 = {
    0: {"discard": 1, "alert": 0, "raw": 1},
    1: {"discard": 0, "alert": 2, "raw": 0},
    2: {"discard": 0, "alert": 2, "raw": 0},
}


def test_primary_counts_match_hand_example() -> None:
    counts = plot.action_counts(PROBS, LABELS, "primary", (0.55,))
    assert counts == PRIMARY_055


def test_two_threshold_counts_match_hand_example() -> None:
    counts = plot.action_counts(PROBS, LABELS, "two_threshold", (0.7, 0.6))
    assert counts == TWO_070_060


@pytest.mark.parametrize(
    ("policy", "taus"),
    [("primary", (0.55,)), ("primary", (0.0,)), ("two_threshold", (0.7, 0.6))],
)
def test_counts_sum_to_class_sizes(policy: str, taus: tuple[float, ...]) -> None:
    counts = plot.action_counts(PROBS, LABELS, policy, taus)
    for cls, size in CLASS_SIZES.items():
        assert sum(counts[cls].values()) == size


def test_zero_primary_tau_never_escalates() -> None:
    counts = plot.action_counts(PROBS, LABELS, "primary", (0.0,))
    assert all(counts[cls]["raw"] == 0 for cls in CLASS_SIZES)


def test_sentinel_discard_threshold_never_discards() -> None:
    counts = plot.action_counts(PROBS, LABELS, "two_threshold", (NEVER, 0.6))
    assert all(counts[cls]["discard"] == 0 for cls in CLASS_SIZES)


def test_sentinel_alert_threshold_never_alerts() -> None:
    counts = plot.action_counts(PROBS, LABELS, "two_threshold", (0.7, NEVER))
    assert all(counts[cls]["alert"] == 0 for cls in CLASS_SIZES)


def test_both_sentinels_send_everything_raw() -> None:
    counts = plot.action_counts(PROBS, LABELS, "two_threshold", (NEVER, NEVER))
    assert all(counts[cls]["raw"] == CLASS_SIZES[cls] for cls in CLASS_SIZES)


def test_primary_counts_agree_with_downlink_actions() -> None:
    actions = downlink.actions(PROBS, taxonomy.HAZARD, 0.55)
    expected = {cls: {"discard": 0, "alert": 0, "raw": 0} for cls in CLASS_SIZES}
    for label, action in zip(LABELS.tolist(), actions, strict=True):
        name = {downlink.DISCARD: "discard", downlink.ALERT: "alert"}.get(action, "raw")
        expected[label][name] += 1
    assert plot.action_counts(PROBS, LABELS, "primary", (0.55,)) == expected


def test_saved_from_counts_matches_two_threshold_point() -> None:
    counts = plot.action_counts(PROBS, LABELS, "two_threshold", (0.7, 0.6))
    point = two_threshold.two_threshold_point(
        PROBS, LABELS, scoring.raw_bytes(len(LABELS)), taxonomy.HAZARD, 0.7, 0.6
    )
    assert plot.saved_from_counts(counts, len(LABELS)) == pytest.approx(point.downlink_saved)


def test_uniform_ece_matches_metrics_ece() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(300, 3))
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = rng.integers(0, 3, size=300).astype(np.int64)
    bins = plot.reliability_bins(probs, labels)
    correct = (np.argmax(probs, axis=1) == labels).astype(np.float64)
    expected = ece(np.max(probs, axis=1), correct, adaptive=False)
    assert plot.uniform_ece(bins, len(labels)) == pytest.approx(expected)
    assert sum(b.count for b in bins) == len(labels)
