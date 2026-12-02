from __future__ import annotations

import math
from functools import cache

import numpy as np
import numpy.typing as npt
import pytest

from eo_triage.eval.calibration import binomial_upper_bound
from eo_triage.eval.downlink import ALERT_BYTES, operating_point
from eo_triage.eval.metrics import softmax
from eo_triage.eval.two_threshold import (
    TwoThresholds,
    select_two_thresholds,
    two_threshold_point,
)

RAW = 524288
HAZ = [1, 2]  # hazard classes for the 3-class examples; class 0 is the clear class

# Eight hand-built tiles, K = 3, hazard classes (1, 2). p_clear = p[0], p_hazard = p[1] + p[2].
#   tile  probs              p_clear  p_hazard  target  class
#   0     [0.7, 0.2, 0.1]    0.7      0.3       0       clear
#   1     [0.1, 0.8, 0.1]    0.1      0.9       1       hazard
#   2     [0.5, 0.3, 0.2]    0.5      0.5       0       clear
#   3     [0.2, 0.3, 0.5]    0.2      0.8       2       hazard
#   4     [0.6, 0.1, 0.3]    0.6      0.4       2       hazard
#   5     [0.05, 0.55, 0.4]  0.05     0.95      0       clear
#   6     [0.9, 0.05, 0.05]  0.9      0.1       0       clear
#   7     [0.3, 0.4, 0.3]    0.3      0.7       1       hazard
PROBS_8 = np.array(
    [
        [0.7, 0.2, 0.1],
        [0.1, 0.8, 0.1],
        [0.5, 0.3, 0.2],
        [0.2, 0.3, 0.5],
        [0.6, 0.1, 0.3],
        [0.05, 0.55, 0.4],
        [0.9, 0.05, 0.05],
        [0.3, 0.4, 0.3],
    ]
)
TARGETS_8 = np.array([0, 1, 0, 2, 2, 0, 0, 1], dtype=np.int64)
RAW_8 = np.full(8, RAW, dtype=np.int64)
RAW_TOTAL_8 = 8 * RAW
SENTINEL = math.nextafter(1.0, 2.0)


def _synthetic(
    seed: int, n: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Seeded 3-class tiles with a signal on the true class; raw tiles at least ALERT_BYTES."""
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, 3, size=n).astype(np.int64)
    logits = rng.normal(size=(n, 3))
    logits[np.arange(n), targets] += 2.0
    probs = softmax(logits)
    raw = rng.integers(ALERT_BYTES, 200_000, size=n).astype(np.int64)
    return probs, targets, raw


@cache
def _rounded_bound(k: int, n: int) -> float:
    return round(binomial_upper_bound(k, n, 0.95), 12)


def test_two_threshold_point_hand_computed_fields() -> None:
    # tau_discard = 0.4 discards p_clear >= 0.4: tiles 0, 2, 4, 6.
    # tau_alert = 0.85 alerts the remaining tiles with p_hazard >= 0.85: tiles 1 (0.9), 5 (0.95).
    # Tiles 3 (0.8) and 7 (0.7) are escalated RAW.
    point = two_threshold_point(PROBS_8, TARGETS_8, RAW_8, HAZ, 0.4, 0.85)
    assert point.tau == 0.4
    # bytes: 4 * 64 + 2 * 4096 + 2 * 524288 = 1057024 of 4194304 raw bytes.
    assert point.downlink_saved == pytest.approx(1.0 - 1057024 / RAW_TOTAL_8)
    # hazard tiles 1, 3, 4, 7: discarded only tile 4 -> 1/4.
    assert point.missed_hazard_rate == 0.25
    # non-hazard tiles 0, 2, 5, 6: alerted only tile 5 -> 1/4.
    assert point.false_alert_rate == 0.25
    # RAW tiles 3 and 7 out of 8.
    assert point.escalation_rate == 0.25
    # hazard tiles alerted: tile 1 only -> 1/4.
    assert point.hazard_recall_alert == 0.25


def test_two_threshold_point_discard_takes_precedence_at_equal_thresholds() -> None:
    # tau_discard = tau_alert = 0.4. Tiles 2 (0.5, 0.5) and 4 (0.6, 0.4) satisfy both conditions
    # and must be DISCARDed. Every other tile has p_hazard >= 0.6, so no tile is RAW.
    point = two_threshold_point(PROBS_8, TARGETS_8, RAW_8, HAZ, 0.4, 0.4)
    # DISCARD: tiles 0, 2, 4, 6 (4 * 64); ALERT: tiles 1, 3, 5, 7 (4 * 4096).
    assert point.downlink_saved == pytest.approx(1.0 - (4 * 64 + 4 * ALERT_BYTES) / RAW_TOTAL_8)
    # If tile 2 or 4 were ALERTed instead, the rates below would change.
    assert point.missed_hazard_rate == 0.25  # tile 4 discarded
    assert point.false_alert_rate == 0.25  # tile 5 alerted; tile 2 is discarded
    assert point.escalation_rate == 0.0
    assert point.hazard_recall_alert == 0.75  # tiles 1, 3, 7 alerted


def test_two_threshold_point_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        two_threshold_point(PROBS_8, TARGETS_8, RAW_8, HAZ, 1.5, 0.5)
    with pytest.raises(ValueError):
        two_threshold_point(PROBS_8, TARGETS_8, RAW_8, HAZ, 0.5, -0.1)
    with pytest.raises(ValueError, match="no hazard"):
        two_threshold_point(PROBS_8, np.zeros(8, dtype=np.int64), RAW_8, HAZ, 0.5, 0.5)
    with pytest.raises(ValueError, match="no non-hazard"):
        two_threshold_point(PROBS_8, np.ones(8, dtype=np.int64), RAW_8, HAZ, 0.5, 0.5)
    with pytest.raises(ValueError, match="raw bytes is zero"):
        two_threshold_point(PROBS_8, TARGETS_8, np.zeros(8, dtype=np.int64), HAZ, 0.5, 0.5)


def test_equal_thresholds_match_downlink_operating_point_for_binary_classes() -> None:
    rng = np.random.default_rng(11)
    probs = softmax(rng.normal(size=(400, 2)) * 2.0)
    targets = rng.integers(0, 2, size=400).astype(np.int64)
    raw = rng.integers(ALERT_BYTES, 200_000, size=400).astype(np.int64)
    # With K = 2, hazard (1,) and t > 0.5: p_clear >= t and p_hazard >= t are mutually exclusive
    # and together cover exactly the confidence >= t tiles, which is the downlink.py rule.
    for t in (0.6, 0.75, 0.9):
        ours = two_threshold_point(probs, targets, raw, [1], t, t)
        reference = operating_point(probs, targets, raw, [1], t)
        assert ours == reference


def test_select_fitted_thresholds_are_minimal_by_brute_force() -> None:
    probs, targets, raw = _synthetic(seed=3, n=200)
    res = select_two_thresholds(probs, targets, raw, HAZ, 0.05, 0.2)
    p_clear = probs[:, [0]].sum(axis=1)
    p_hazard = probs[:, [1, 2]].sum(axis=1)
    is_hazard = np.isin(targets, HAZ)
    n_h = int(np.count_nonzero(is_hazard))
    n_nh = targets.shape[0] - n_h

    assert res.tau_discard is not None and res.tau_alert is not None
    assert res.point is not None and res.missed_count is not None
    assert res.false_alert_count is not None

    # Discard threshold: the chosen one meets the cap and every smaller candidate violates it.
    def missed_at(t: float) -> int:
        return int(np.count_nonzero(is_hazard & (p_clear >= t)))

    candidates_d = sorted(set(p_clear.tolist())) + [SENTINEL]
    assert res.tau_discard in candidates_d
    assert res.missed_count == missed_at(res.tau_discard)
    assert _rounded_bound(res.missed_count, n_h) <= 0.05
    assert res.missed_bound == _rounded_bound(res.missed_count, n_h)
    for candidate in candidates_d:
        if candidate < res.tau_discard:
            assert _rounded_bound(missed_at(candidate), n_h) > 0.05

    # Alert threshold, among tiles not discarded at tau_discard.
    kept = p_clear < res.tau_discard

    def false_at(t: float) -> int:
        return int(np.count_nonzero(~is_hazard & kept & (p_hazard >= t)))

    candidates_a = sorted(set(p_hazard[kept].tolist())) + [SENTINEL]
    assert res.tau_alert in candidates_a
    assert res.false_alert_count == false_at(res.tau_alert)
    assert _rounded_bound(res.false_alert_count, n_nh) <= 0.2
    assert res.false_alert_bound == _rounded_bound(res.false_alert_count, n_nh)
    for candidate in candidates_a:
        if candidate < res.tau_alert:
            assert _rounded_bound(false_at(candidate), n_nh) > 0.2

    # The returned point is the policy at the fitted pair, with rates matching the counts.
    assert res.point.tau == res.tau_discard
    assert res.point.missed_hazard_rate == res.missed_count / n_h
    assert res.point.false_alert_rate == res.false_alert_count / n_nh
    assert res.point == two_threshold_point(
        probs, targets, raw, HAZ, res.tau_discard, res.tau_alert
    )
    assert res.hazard_count == n_h and res.nonhazard_count == n_nh


def test_larger_false_alert_cap_never_lowers_downlink_savings() -> None:
    probs, targets, raw = _synthetic(seed=5, n=200)
    savings: list[float] = []
    for cap in (0.05, 0.1, 0.2, 0.4, 0.6):
        res = select_two_thresholds(probs, targets, raw, HAZ, 0.05, cap)
        if res.point is not None:
            savings.append(res.point.downlink_saved)
    assert len(savings) >= 2
    assert all(a <= b for a, b in zip(savings, savings[1:], strict=False))


def test_unreachable_caps_return_none_fields() -> None:
    probs, targets, raw = _synthetic(seed=7, n=200)
    n_h = int(np.count_nonzero(np.isin(targets, HAZ)))
    n_nh = targets.shape[0] - n_h

    # Even zero observed misses cannot reach a 1e-4 Clopper-Pearson bound with ~130 hazard tiles.
    none_missed = select_two_thresholds(probs, targets, raw, HAZ, 1e-4, 0.2)
    assert none_missed == TwoThresholds(
        missed_cap=1e-4,
        false_alert_cap=0.2,
        confidence=0.95,
        tau_discard=None,
        tau_alert=None,
        missed_count=None,
        false_alert_count=None,
        hazard_count=n_h,
        nonhazard_count=n_nh,
        missed_bound=None,
        false_alert_bound=None,
        point=None,
    )

    # The discard threshold is found, but no alert threshold meets the false-alert cap.
    none_false = select_two_thresholds(probs, targets, raw, HAZ, 0.05, 1e-4)
    assert none_false.tau_discard is not None and none_false.missed_count is not None
    assert none_false.missed_bound is not None
    assert none_false.tau_alert is None
    assert none_false.false_alert_count is None
    assert none_false.false_alert_bound is None
    assert none_false.point is None
    assert none_false.hazard_count == n_h and none_false.nonhazard_count == n_nh


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5, float("nan")])
def test_select_rejects_caps_outside_open_unit_interval(bad: float) -> None:
    probs, targets, raw = _synthetic(seed=1, n=50)
    with pytest.raises(ValueError):
        select_two_thresholds(probs, targets, raw, HAZ, bad, 0.2)
    with pytest.raises(ValueError):
        select_two_thresholds(probs, targets, raw, HAZ, 0.05, bad)
    with pytest.raises(ValueError):
        select_two_thresholds(probs, targets, raw, HAZ, 0.05, 0.2, confidence=bad)


def test_sentinel_threshold_is_accepted_and_never_fires() -> None:
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    targets = np.array([0, 1, 1])
    raw = np.full(3, 524288, dtype=np.int64)
    never = math.nextafter(1.0, 2.0)
    point = two_threshold_point(probs, targets, raw, (1,), never, never)
    assert point.escalation_rate == 1.0
    assert point.missed_hazard_rate == 0.0
    with pytest.raises(ValueError):
        two_threshold_point(probs, targets, raw, (1,), 1.5, 0.5)
