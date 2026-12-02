from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from eo_triage.eval.calibration import (
    VectorScaling,
    binomial_upper_bound,
    class_bias,
    fit_temperature,
    fit_vector_scaling,
    select_threshold,
)
from eo_triage.eval.metrics import nll, softmax

RAW = 524288


def _sample_labels(probs: npt.NDArray[np.float64], seed: int) -> npt.NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    cumulative = np.cumsum(probs, axis=1)
    u = rng.random((probs.shape[0], 1))
    return np.argmax(u < cumulative, axis=1).astype(np.int64)


def test_fit_temperature_recovers_known_temperature() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 3)) * 2.0
    y = _sample_labels(softmax(z, 2.5), seed=1)

    t_hat = fit_temperature(z, y)

    assert abs(t_hat - 2.5) < 0.15
    fitted_nll = nll(softmax(z, t_hat), y)
    assert fitted_nll <= nll(softmax(z, 1.0), y)
    assert fitted_nll <= nll(softmax(z, 2.5), y) + 1e-9


def test_fit_temperature_raises_when_optimum_is_at_a_bound() -> None:
    rng = np.random.default_rng(2)
    z = rng.normal(size=(200, 3))
    y = np.argmax(z, axis=1).astype(np.int64)  # every prediction correct: T wants to go to 0

    with pytest.raises(ValueError, match="lower bound"):
        fit_temperature(z, y, log_bounds=(-0.5, 0.5))


def test_fit_vector_scaling_recovers_parameters() -> None:
    rng = np.random.default_rng(3)
    z = rng.normal(size=(4000, 3)) * 2.0
    w_true = np.array([1.5, 0.7, 1.0])
    b_true = np.array([0.3, -0.2, -0.1])
    y = _sample_labels(softmax(z * w_true + b_true), seed=4)

    fitted = fit_vector_scaling(z, y, l2=1e-6)

    assert np.allclose(fitted.scale, w_true, atol=0.15)
    b_hat = np.asarray(fitted.bias)
    assert np.allclose(b_hat - b_hat.mean(), b_true - b_true.mean(), atol=0.15)

    t_hat = fit_temperature(z, y)
    vector_nll = nll(softmax(fitted.apply(z)), y)
    assert vector_nll <= nll(softmax(z, t_hat), y) + 1e-6


def test_vector_scaling_apply_broadcasts_per_class() -> None:
    scaling = VectorScaling(scale=(2.0, 0.5), bias=(1.0, -1.0))
    out = scaling.apply(np.array([[1.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(out, [[3.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        scaling.apply(np.zeros((2, 3)))


def test_class_bias_hand_computed_example() -> None:
    probs = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.1, 0.8], [0.4, 0.4, 0.2]])
    labels = np.array([0, 1, 2, 2], dtype=np.int64)
    # mean prob = [0.325, 0.325, 0.35]; frequency = [0.25, 0.25, 0.5]
    assert np.allclose(class_bias(probs, labels), [0.075, 0.075, -0.15])


def test_class_bias_sums_to_zero_on_normalised_probs() -> None:
    rng = np.random.default_rng(5)
    probs = softmax(rng.normal(size=(300, 4)))
    labels = _sample_labels(probs, seed=6)
    assert abs(float(np.sum(class_bias(probs, labels)))) < 1e-12


def test_binomial_upper_bound_known_values() -> None:
    assert binomial_upper_bound(0, 319, 0.95) == pytest.approx(
        1.0 - 0.05 ** (1.0 / 319.0), abs=1e-9
    )
    assert binomial_upper_bound(9, 319) <= 0.05
    assert binomial_upper_bound(10, 319) > 0.05
    assert binomial_upper_bound(2, 319) <= 0.02
    assert binomial_upper_bound(3, 319) > 0.02
    assert binomial_upper_bound(319, 319) == 1.0


def test_binomial_upper_bound_monotone_in_k() -> None:
    values = [binomial_upper_bound(k, 40) for k in range(41)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))


@pytest.mark.parametrize(
    ("k", "n", "confidence"),
    [(-1, 5, 0.95), (6, 5, 0.95), (0, 0, 0.95), (1, 5, 0.0), (1, 5, 1.0)],
)
def test_binomial_upper_bound_rejects_invalid_inputs(k: int, n: int, confidence: float) -> None:
    with pytest.raises(ValueError):
        binomial_upper_bound(k, n, confidence)


def _hand_example() -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Ten tiles, K=2, hazard class 1, five hazard tiles (targets 1) and five nominal (targets 0).

    Each row is (confidence, predicted_hazard, target). Hazard tiles h2, h3, h4 are predicted
    nominal, so they are missed unless escalated. Tile n4 is a false alert.
    """
    rows = [
        (0.90, 1, 1),  # h1
        (0.60, 0, 1),  # h2
        (0.70, 0, 1),  # h3
        (0.80, 0, 1),  # h4
        (0.95, 1, 1),  # h5
        (0.90, 0, 0),  # n1
        (0.85, 0, 0),  # n2
        (0.75, 0, 0),  # n3
        (0.65, 1, 0),  # n4 (false alert)
        (0.55, 0, 0),  # n5
    ]
    conf = np.array([r[0] for r in rows])
    predicted_hazard = np.array([r[1] for r in rows], dtype=bool)
    probs = np.zeros((len(rows), 2))
    probs[predicted_hazard, 1] = conf[predicted_hazard]
    probs[predicted_hazard, 0] = 1.0 - conf[predicted_hazard]
    probs[~predicted_hazard, 0] = conf[~predicted_hazard]
    probs[~predicted_hazard, 1] = 1.0 - conf[~predicted_hazard]
    targets = np.array([r[2] for r in rows], dtype=np.int64)
    raw = np.full(len(rows), RAW, dtype=np.int64)
    return probs, targets, raw


# Hand-computed operating points on the example above (total raw = 10 * RAW):
#   tau 0.65: escalate {h2, n5}; missed {h3, h4} = 2/5; transmitted 2 RAW + 3*4096 + 5*64
#             -> downlink_saved 0.797595
#   tau 0.75: escalate {h2, h3, n4, n5}; missed {h4} = 1/5; transmitted 4 RAW + 2*4096 + 4*64
#             -> downlink_saved 0.598389
#   tau 0.85: escalate {h2, h3, h4, n3, n4, n5}; missed 0/5; transmitted 6 RAW + 2*4096 + 2*64
#             -> downlink_saved 0.398413
def test_select_threshold_hand_checked_rules() -> None:
    probs, targets, raw = _hand_example()
    cap = 0.46

    empirical = select_threshold(probs, targets, raw, [1], cap, "empirical")
    assert empirical.tau == pytest.approx(0.65)
    assert empirical.missed_count == 2
    assert empirical.bound == pytest.approx(0.4)
    assert empirical.hazard_count == 5
    assert empirical.point is not None
    assert empirical.point.downlink_saved == pytest.approx(0.797595, abs=1e-6)

    # (k + 1) / 6 <= 0.46 admits k <= 1 only.
    conformal = select_threshold(probs, targets, raw, [1], cap, "conformal")
    assert conformal.tau == pytest.approx(0.75)
    assert conformal.missed_count == 1
    assert conformal.bound == pytest.approx(2.0 / 6.0)
    assert conformal.point is not None
    assert conformal.point.downlink_saved == pytest.approx(0.598389, abs=1e-6)

    # Clopper-Pearson k=0 bound is 1 - 0.05**(1/5) = 0.4507 <= 0.46; k=1 exceeds the cap.
    cp = select_threshold(probs, targets, raw, [1], cap, "clopper_pearson")
    assert cp.tau == pytest.approx(0.85)
    assert cp.missed_count == 0
    assert cp.bound == pytest.approx(1.0 - 0.05**0.2, abs=1e-9)
    assert cp.point is not None
    assert cp.point.downlink_saved == pytest.approx(0.398413, abs=1e-6)


def test_select_threshold_returns_none_when_cap_unreachable() -> None:
    probs, targets, raw = _hand_example()
    # Clopper-Pearson k=0 bound 0.4507 exceeds 0.40, so no tau qualifies.
    cp = select_threshold(probs, targets, raw, [1], 0.40, "clopper_pearson")
    assert cp.tau is None
    assert cp.missed_count is None
    assert cp.bound is None
    assert cp.point is None
    assert cp.hazard_count == 5


def test_select_threshold_savings_ordering_on_random_example() -> None:
    rng = np.random.default_rng(7)
    probs = softmax(rng.normal(size=(400, 3)) * 2.0)
    targets = _sample_labels(probs, seed=8)
    raw = rng.integers(200_000, 600_000, size=400).astype(np.int64)

    for cap in (0.05, 0.1, 0.2, 0.3):
        saved: dict[str, float] = {}
        for rule in ("empirical", "conformal", "clopper_pearson"):
            result = select_threshold(probs, targets, raw, [2], cap, rule)
            saved[rule] = result.point.downlink_saved if result.point else -np.inf
        assert saved["clopper_pearson"] <= saved["conformal"] <= saved["empirical"]


def test_bound_ordering_clopper_pearson_above_conformal_above_empirical() -> None:
    for n in range(1, 60):
        for k in range(n):
            cp = binomial_upper_bound(k, n)
            conformal = (k + 1) / (n + 1)
            assert cp >= conformal - 1e-9
            assert conformal >= k / n


@pytest.mark.parametrize("cap", [0.0, 1.0])
def test_select_threshold_rejects_cap_outside_unit_interval(cap: float) -> None:
    probs, targets, raw = _hand_example()
    with pytest.raises(ValueError, match="cap must lie"):
        select_threshold(probs, targets, raw, [1], cap, "empirical")


def test_select_threshold_rejects_unknown_rule() -> None:
    probs, targets, raw = _hand_example()
    with pytest.raises(ValueError, match="rule must be"):
        select_threshold(probs, targets, raw, [1], 0.4, "bayes")


def test_frozen_probs_ignore_a_per_tile_constant() -> None:
    from eo_triage.eval.calibration import frozen_probs

    rng = np.random.default_rng(11)
    z = rng.normal(size=(50, 3))
    shifted = z + rng.normal(size=(50, 1)) * 5.0  # e.g. log-probabilities instead of logits
    records = (
        {"method": "temperature", "temperature": 1.7},
        {
            "method": "vector_scaling",
            "vector_scaling": {"scale": [1.0, 0.7, 0.9], "bias": [0.4, 0.3, -0.7]},
        },
    )
    for record in records:
        for variant in ("raw", "recalibrated"):
            assert np.allclose(
                frozen_probs(record, z, variant), frozen_probs(record, shifted, variant)
            )
    with pytest.raises(ValueError):
        frozen_probs(records[0], z, "other")
