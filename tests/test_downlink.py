from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from eo_triage.eval.downlink import (
    ALERT,
    ALERT_BYTES,
    DISCARD,
    DISCARD_BYTES,
    RAW,
    OperatingPoint,
    actions,
    area_under_risk_downlink,
    best_saving_at_missed_cap,
    downlink_bytes,
    operating_point,
    pareto_sweep,
)
from eo_triage.eval.metrics import softmax

# Six hand-computed tiles, K = 3, hazard class {2}.
#   tile  target  argmax  conf  raw bytes
#   0     2       2       0.8   10000   (hazard, alert)
#   1     2       0       0.6   20000   (hazard, discarded unless escalated)
#   2     0       2       0.6    5000   (nominal, alerted = false alert)
#   3     0       0       0.7    8000   (nominal, discarded)
#   4     2       1       0.5   30000   (hazard, predicted nominal)
#   5     1       1       0.9    6000   (nominal, discarded)
PROBS = np.array(
    [
        [0.1, 0.1, 0.8],
        [0.6, 0.3, 0.1],
        [0.2, 0.2, 0.6],
        [0.7, 0.2, 0.1],
        [0.3, 0.5, 0.2],
        [0.05, 0.9, 0.05],
    ]
)
TARGETS = np.array([2, 2, 0, 0, 2, 1])
RAW_BYTES = np.array([10000, 20000, 5000, 8000, 30000, 6000], dtype=np.int64)
HAZARD = [2]
RAW_TOTAL = int(RAW_BYTES.sum())  # 79000


def _random_tiles(
    seed: int, n: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    rng = np.random.default_rng(seed)
    probs = softmax(rng.normal(size=(n, 3)) * 2.0)
    targets = rng.integers(0, 3, size=n).astype(np.int64)
    raw = rng.integers(ALERT_BYTES, 200_000, size=n).astype(np.int64)
    return probs, targets, raw


def test_actions_at_tau_0_6_match_hand_computation() -> None:
    # Escalate c < 0.6: only tile 4 (c = 0.5). Tiles 1 and 2 have c == 0.6 and are not escalated.
    got = actions(PROBS, HAZARD, 0.6)
    assert got == [ALERT, DISCARD, ALERT, DISCARD, RAW, DISCARD]


def test_downlink_bytes_follow_byte_model() -> None:
    got = downlink_bytes(actions(PROBS, HAZARD, 0.6), RAW_BYTES)
    assert got.dtype == np.int64
    assert got.tolist() == [4096, 64, 4096, 64, 30000, 64]
    assert DISCARD_BYTES == 64 and ALERT_BYTES == 4096


def test_operating_point_fields_at_tau_0_6() -> None:
    # bytes = 4096 + 64 + 4096 + 64 + 30000 + 64 = 38384
    # downlink_saved = 1 - 38384 / 79000
    # H = {0, 1, 4}; discarded hazards = {1} -> missed = 1/3
    # non-hazard {2, 3, 5}; alerted = {2} -> false alert = 1/3
    # RAW count = 1 of 6 -> escalation = 1/6
    # hazard alerted = {0} -> recall via alert = 1/3
    point = operating_point(PROBS, TARGETS, RAW_BYTES, HAZARD, 0.6)
    assert isinstance(point, OperatingPoint)
    assert point.tau == 0.6
    assert point.downlink_saved == pytest.approx(1 - 38384 / RAW_TOTAL)
    assert point.missed_hazard_rate == pytest.approx(1 / 3)
    assert point.false_alert_rate == pytest.approx(1 / 3)
    assert point.escalation_rate == pytest.approx(1 / 6)
    assert point.hazard_recall_alert == pytest.approx(1 / 3)


def test_operating_point_at_tau_zero_never_escalates() -> None:
    assert all(a != RAW for a in actions(PROBS, HAZARD, 0.0))
    point = operating_point(PROBS, TARGETS, RAW_BYTES, HAZARD, 0.0)
    # bytes = 4096 + 64 + 4096 + 64 + 64 + 64 = 8448; missed = {1, 4} of H -> 2/3
    assert point.escalation_rate == 0.0
    assert point.downlink_saved == pytest.approx(1 - 8448 / RAW_TOTAL)
    assert point.missed_hazard_rate == pytest.approx(2 / 3)


def test_operating_point_at_tau_one_escalates_everything_below_certainty() -> None:
    point = operating_point(PROBS, TARGETS, RAW_BYTES, HAZARD, 1.0)
    assert point.escalation_rate == 1.0
    assert point.downlink_saved == pytest.approx(0.0)
    assert point.missed_hazard_rate == 0.0
    assert point.false_alert_rate == 0.0


@pytest.mark.parametrize("bad_tau", [1.5, -0.1, float("nan")])
def test_tau_outside_unit_interval_is_rejected(bad_tau: float) -> None:
    with pytest.raises(ValueError):
        actions(PROBS, HAZARD, bad_tau)
    with pytest.raises(ValueError):
        operating_point(PROBS, TARGETS, RAW_BYTES, HAZARD, bad_tau)


def test_no_hazard_tiles_raises() -> None:
    targets = np.array([0, 1, 1, 0, 1, 1])
    with pytest.raises(ValueError):
        operating_point(PROBS, targets, RAW_BYTES, HAZARD, 0.5)


def test_no_nonhazard_tiles_raises() -> None:
    targets = np.full(6, 2)
    with pytest.raises(ValueError):
        operating_point(PROBS, targets, RAW_BYTES, HAZARD, 0.5)


def test_pareto_sweep_is_monotone_on_random_tiles() -> None:
    probs, targets, raw = _random_tiles(seed=2024, n=200)
    points = pareto_sweep(probs, targets, raw, [2])
    assert len(points) > 2
    taus = [p.tau for p in points]
    assert taus == sorted(taus)
    assert taus[0] == 0.0 and taus[-1] == 1.0
    for before, after in zip(points, points[1:], strict=False):
        assert after.missed_hazard_rate <= before.missed_hazard_rate
        assert after.downlink_saved <= before.downlink_saved


def test_pareto_sweep_sorts_explicit_taus() -> None:
    points = pareto_sweep(PROBS, TARGETS, RAW_BYTES, HAZARD, taus=[1.0, 0.0, 0.6])
    assert [p.tau for p in points] == [0.0, 0.6, 1.0]


def test_best_saving_at_missed_cap_on_hand_example() -> None:
    # Default grid: 0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.
    # missed:  2/3, 2/3, 1/3, 0, 0, 0, 0
    # saved:   at tau 0.7 transmitted = 59224 (best among missed = 0); at tau 0.6 = 38384.
    points = pareto_sweep(PROBS, TARGETS, RAW_BYTES, HAZARD)
    assert [p.tau for p in points] == [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    zero_missed = best_saving_at_missed_cap(points, 0.0)
    assert zero_missed is not None and zero_missed.tau == 0.7
    assert zero_missed.downlink_saved == pytest.approx(1 - 59224 / RAW_TOTAL)

    third = best_saving_at_missed_cap(points, 1 / 3)
    assert third is not None and third.tau == 0.6

    half = best_saving_at_missed_cap(points, 0.5)
    assert half is not None and half.tau == 0.6


def test_best_saving_at_missed_cap_returns_none_when_impossible() -> None:
    points = pareto_sweep(PROBS, TARGETS, RAW_BYTES, HAZARD, taus=[0.0])
    assert best_saving_at_missed_cap(points, 0.5) is None


def test_best_saving_at_missed_cap_ties_prefer_smaller_tau() -> None:
    a = OperatingPoint(0.2, 0.5, 0.0, 0.0, 0.0, 1.0)
    b = OperatingPoint(0.1, 0.5, 0.0, 0.0, 0.0, 1.0)
    chosen = best_saving_at_missed_cap([a, b], 0.0)
    assert chosen is b


def test_area_under_risk_downlink_trapezoid() -> None:
    # Missed 1 at saved 0 and missed 0 at saved 1: trapezoid area = (1 - 0) * (1 + 0) / 2 = 0.5.
    points = [
        OperatingPoint(0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        OperatingPoint(1.0, 1.0, 0.0, 0.0, 1.0, 0.0),
    ]
    assert area_under_risk_downlink(points) == pytest.approx(0.5)
    # Duplicated (saved, missed) pairs do not change the area.
    assert area_under_risk_downlink(points + [points[0]]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        area_under_risk_downlink([])
