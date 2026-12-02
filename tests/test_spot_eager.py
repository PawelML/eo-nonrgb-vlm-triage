"""S5 spot-check parity helper: ID check, flip rate and the 2% boundary (CPU only)."""

from __future__ import annotations

import numpy as np
import pytest

from eo_triage.eval.parity import SPOT_FLIP_RATE_MAX, spot_parity

IDS = [f"tile-{i:03d}" for i in range(10)]


def _logits(n: int) -> np.ndarray:
    base = np.array([-0.2, -1.5, -2.0])  # argmax 0
    return np.asarray(np.tile(base, (n, 1)), dtype=np.float64)


def _flip(rows: np.ndarray, indices: list[int]) -> np.ndarray:
    out = np.array(rows, dtype=np.float64)
    for i in indices:
        out[i] = [-1.5, -0.2, -2.0]  # argmax moves from 0 to 1
    return out


def test_limit_is_two_percent() -> None:
    assert SPOT_FLIP_RATE_MAX == 0.02


def test_matching_ids_and_identical_logits_pass() -> None:
    logits = _logits(10)
    result, passed = spot_parity(IDS, logits, IDS, logits, SPOT_FLIP_RATE_MAX)
    assert passed is True
    assert result["decisions"] == 10
    assert result["top1_flips"] == 0
    assert result["top1_flip_rate"] == 0.0


def test_reference_longer_than_run_is_compared_on_its_prefix() -> None:
    reference = _logits(12)
    ids_long = IDS + ["tile-010", "tile-011"]
    result, passed = spot_parity(ids_long, reference, IDS, _logits(10), SPOT_FLIP_RATE_MAX)
    assert passed is True
    assert result["decisions"] == 10


def test_mismatched_ids_raise() -> None:
    logits = _logits(10)
    swapped = [IDS[1], IDS[0], *IDS[2:]]
    with pytest.raises(ValueError, match="sample_ids differ"):
        spot_parity(swapped, logits, IDS, logits, SPOT_FLIP_RATE_MAX)


def test_reference_shorter_than_run_raises() -> None:
    with pytest.raises(ValueError, match="reference holds"):
        spot_parity(IDS[:5], _logits(5), IDS, _logits(10), SPOT_FLIP_RATE_MAX)


def test_flip_rate_on_ten_rows() -> None:
    reference = _logits(10)
    candidate = _flip(reference, [2, 5, 7])
    result, passed = spot_parity(IDS, reference, IDS, candidate, SPOT_FLIP_RATE_MAX)
    assert result["top1_flips"] == 3
    assert result["top1_flip_rate"] == pytest.approx(0.3)
    assert passed is False


def test_ten_rows_with_one_flip_fail_the_two_percent_limit() -> None:
    reference = _logits(10)
    candidate = _flip(reference, [4])
    result, passed = spot_parity(IDS, reference, IDS, candidate, SPOT_FLIP_RATE_MAX)
    assert result["top1_flip_rate"] == pytest.approx(0.1)
    assert passed is False


def test_exactly_two_percent_passes() -> None:
    n = 100
    ids = [f"tile-{i:03d}" for i in range(n)]
    reference = _logits(n)
    result, passed = spot_parity(ids, reference, ids, _flip(reference, [3, 60]), SPOT_FLIP_RATE_MAX)
    assert result["top1_flips"] == 2
    assert result["top1_flip_rate"] == SPOT_FLIP_RATE_MAX
    assert passed is True


def test_one_flip_above_two_percent_fails() -> None:
    n = 100
    ids = [f"tile-{i:03d}" for i in range(n)]
    reference = _logits(n)
    _, passed = spot_parity(ids, reference, ids, _flip(reference, [3, 60, 90]), SPOT_FLIP_RATE_MAX)
    assert passed is False
