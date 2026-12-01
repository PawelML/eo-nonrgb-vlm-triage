from __future__ import annotations

import json
import math

import numpy as np
import numpy.typing as npt
import pytest

from eo_triage.eval.metrics import (
    brier,
    classification_report,
    confusion_matrix,
    ece,
    macro_f1,
    nll,
    per_class_recall,
    softmax,
)
from eo_triage.eval.parity import logit_parity


def _one_hot(targets: list[int], k: int) -> npt.NDArray[np.float64]:
    return np.eye(k, dtype=np.float64)[np.asarray(targets)]


# --- ECE -------------------------------------------------------------------------------------


def test_ece_perfect_confident_correct_is_zero() -> None:
    conf = np.array([1.0, 1.0, 1.0, 1.0])
    correct = np.array([1, 1, 1, 1])
    assert ece(conf, correct, adaptive=False) == 0.0
    assert ece(conf, correct, adaptive=True) == 0.0


def test_ece_uniform_hand_example_15_bins() -> None:
    # confidence [0.5, 0.6, 0.9, 1.0], correct [1, 0, 1, 1], 15 uniform bins, N = 4.
    # Edges are k/15. 0.5 -> bin 7 (8/15 is the first edge >= 0.5), 0.6 -> bin 8 (9/15 == 0.6),
    # 0.9 -> bin 13 (14/15), 1.0 -> bin 14. Four distinct bins, one sample each:
    #   |1 - 0.5| + |0 - 0.6| + |1 - 0.9| + |1 - 1.0| = 0.5 + 0.6 + 0.1 + 0 = 1.2
    #   ECE = 1.2 / 4 = 0.3
    conf = np.array([0.5, 0.6, 0.9, 1.0])
    correct = np.array([1, 0, 1, 1])
    assert ece(conf, correct, adaptive=False, bins=15) == pytest.approx(0.3)
    # With 15 equal-mass bins and N = 4 each sample is its own bin, so the result is identical.
    assert ece(conf, correct, adaptive=True, bins=15) == pytest.approx(0.3)


def test_ece_uniform_and_adaptive_differ_hand_example_2_bins() -> None:
    # confidence [0.1, 0.2, 0.3, 0.9], correct [0, 0, 1, 1], N = 4.
    # Uniform bins (edges 0.5, 1.0):
    #   bin 0 = {0.1, 0.2, 0.3}: sum(correct - conf) = (0-0.1)+(0-0.2)+(1-0.3) = 0.4
    #   bin 1 = {0.9}:           sum(correct - conf) = (1-0.9) = 0.1
    #   ECE = (0.4 + 0.1) / 4 = 0.125
    # Adaptive bins (sorted, split into two groups of two):
    #   group A = {0.1, 0.2}: (0-0.1)+(0-0.2) = -0.3  -> |.| = 0.3
    #   group B = {0.3, 0.9}: (1-0.3)+(1-0.9) = 0.8   -> |.| = 0.8
    #   ECE = (0.3 + 0.8) / 4 = 0.275
    conf = np.array([0.1, 0.2, 0.3, 0.9])
    correct = np.array([0, 0, 1, 1])
    assert ece(conf, correct, adaptive=False, bins=2) == pytest.approx(0.125)
    assert ece(conf, correct, adaptive=True, bins=2) == pytest.approx(0.275)


def test_ece_bin_boundary_goes_to_lower_bin() -> None:
    # Bins (edges 0.5, 1.0). 0.5 is exactly an edge and goes to bin 0 (side="left").
    # bin 0 = {0.5}: |0 - 0.5| = 0.5; bin 1 = {0.9}: |1 - 0.9| = 0.1; ECE = 0.6 / 2 = 0.3.
    # If 0.5 were in bin 1 the result would be |(0-0.5)+(1-0.9)| / 2 = 0.2.
    conf = np.array([0.5, 0.9])
    correct = np.array([0, 1])
    assert ece(conf, correct, adaptive=False, bins=2) == pytest.approx(0.3)


def test_ece_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        ece(np.array([0.5]), np.array([1, 0]), adaptive=False)
    with pytest.raises(ValueError):
        ece(np.array([1.2]), np.array([1]), adaptive=False)
    with pytest.raises(ValueError):
        ece(np.array([]), np.array([]), adaptive=True)


# --- Brier / NLL -----------------------------------------------------------------------------


def test_brier_and_nll_perfect_predictions() -> None:
    probs = np.eye(2)
    targets = np.array([0, 1])
    assert brier(probs, targets) == pytest.approx(0.0, abs=1e-12)
    assert nll(probs, targets) == pytest.approx(0.0, abs=1e-12)


def test_uniform_two_class_fifty_percent_accuracy() -> None:
    # All probabilities 0.5; targets [0, 0, 1, 1]; argmax ties resolve to class 0, so the
    # predictions are [0, 0, 0, 0] and correct = [1, 1, 0, 0].
    probs = np.full((4, 2), 0.5)
    targets = np.array([0, 0, 1, 1])
    correct = np.array([1, 1, 0, 0])
    assert ece(np.full(4, 0.5), correct, adaptive=False, bins=15) == pytest.approx(0.0)
    # Per sample: (0.5-1)^2 + (0.5-0)^2 = 0.5
    assert brier(probs, targets) == pytest.approx(0.5)
    # Per sample: -ln(0.5) = ln 2
    assert nll(probs, targets) == pytest.approx(math.log(2.0))


def test_nll_floors_zero_probability() -> None:
    probs = np.array([[1.0, 0.0]])
    targets = np.array([1])
    assert nll(probs, targets) == pytest.approx(-math.log(1e-12))


# --- Macro-F1, recall, confusion -------------------------------------------------------------


def test_macro_f1_three_class_hand_example() -> None:
    # targets [0, 0, 1, 1, 2, 2], predictions [0, 1, 1, 2, 2, 2]
    # Confusion (rows truth, cols prediction):
    #   [[1, 1, 0],
    #    [0, 1, 1],
    #    [0, 0, 2]]
    # Class 0: TP 1, FP 0, FN 1 -> F1 = 2/(2+0+1) = 2/3
    # Class 1: TP 1, FP 1, FN 1 -> F1 = 2/(2+1+1) = 1/2
    # Class 2: TP 2, FP 1, FN 0 -> F1 = 4/(4+1+0) = 4/5
    # Macro-F1 = (2/3 + 1/2 + 4/5) / 3 = 59/90
    preds = np.array([0, 1, 1, 2, 2, 2])
    targets = np.array([0, 0, 1, 1, 2, 2])
    assert macro_f1(preds, targets, 3) == pytest.approx(59 / 90)
    assert per_class_recall(preds, targets, 3) == [0.5, 0.5, 1.0]
    assert confusion_matrix(preds, targets, 3).tolist() == [[1, 1, 0], [0, 1, 1], [0, 0, 2]]


def test_macro_f1_skips_absent_classes_and_counts_predicted_only_classes() -> None:
    preds = np.array([0, 1, 1, 2, 2, 2])
    targets = np.array([0, 0, 1, 1, 2, 2])
    # Class 3 has neither support nor predictions and is skipped.
    assert macro_f1(preds, targets, 4) == pytest.approx(59 / 90)
    # Class 1 is predicted but absent from targets: F1 = 0 and it counts in the average.
    # Class 2 has neither and is skipped. Class 0: TP 1, FN 1 -> 2/3.  Macro = (2/3 + 0) / 2.
    assert macro_f1(np.array([0, 1]), np.array([0, 0]), 3) == pytest.approx(1 / 3)


def test_per_class_recall_none_for_absent_class() -> None:
    recall = per_class_recall(np.array([0, 1]), np.array([0, 1]), 3)
    assert recall == [1.0, 1.0, None]


# --- Softmax ---------------------------------------------------------------------------------


def test_softmax_rows_sum_to_one_and_is_stable() -> None:
    probs = softmax(np.array([[1000.0, 999.0], [0.0, 0.0]]))
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[1] == pytest.approx([0.5, 0.5])


def test_softmax_temperature_keeps_argmax_and_lowers_confidence() -> None:
    logits = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    p1 = softmax(logits)
    p2 = softmax(logits, temperature=2.0)
    assert np.array_equal(np.argmax(p1, axis=1), np.argmax(p2, axis=1))
    assert np.all(np.max(p2, axis=1) < np.max(p1, axis=1))
    assert np.allclose(softmax(logits, temperature=1.0), p1)


def test_softmax_rejects_non_positive_temperature() -> None:
    with pytest.raises(ValueError):
        softmax(np.array([[1.0, 0.0]]), temperature=0.0)


# --- Classification report -------------------------------------------------------------------


def test_classification_report_small_example() -> None:
    # Predictions [0, 1, 0, 1]; targets [0, 1, 1, 1]; accuracy 3/4.
    # Confusion rows = truth: class 0 -> [1, 0]; class 1 -> [1, 2].
    # Class 0: TP 1, FP 1, FN 0 -> F1 = 2/3. Class 1: TP 2, FP 0, FN 1 -> F1 = 4/5.
    # Macro-F1 = (2/3 + 4/5) / 2 = 11/15.
    logits = np.array([[5.0, 0.0], [0.0, 5.0], [5.0, 0.0], [0.0, 5.0]])
    targets = np.array([0, 1, 1, 1])
    report = classification_report(logits, targets)
    assert report.n == 4
    assert report.accuracy == pytest.approx(0.75)
    assert report.macro_f1 == pytest.approx(11 / 15)
    assert report.confusion == ((1, 0), (1, 2))
    assert report.per_class_recall == pytest.approx((1.0, 2 / 3))
    payload = report.to_dict()
    assert payload["confusion"] == [[1, 0], [1, 2]]
    json.dumps(payload)


# --- Logit parity ----------------------------------------------------------------------------


def test_parity_identical_inputs_are_zero() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(8, 5))
    result = logit_parity(ref, ref.copy())
    assert result == {
        "max_abs_error": 0.0,
        "rmse": 0.0,
        "kl_mean": 0.0,
        "kl_p99": 0.0,
        "argmax_flip_rate": 0.0,
    }


def test_parity_constant_row_shift_is_zero_error() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(6, 4))
    shift = rng.normal(size=(6, 1)) * 10.0
    result = logit_parity(ref, ref + shift)
    assert result["max_abs_error"] == pytest.approx(0.0, abs=1e-9)
    assert result["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert result["kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert result["argmax_flip_rate"] == 0.0


def test_parity_one_flipped_row_gives_flip_rate_one_over_n() -> None:
    ref = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0], [2.0, 0.0, 0.0]])
    cand = ref.copy()
    cand[0] = [0.0, 2.0, 0.0]
    result = logit_parity(ref, cand)
    assert result["argmax_flip_rate"] == pytest.approx(1 / 4)


def test_parity_known_kl_and_centered_error() -> None:
    # ref [0, 0] -> p = [0.5, 0.5]; cand [0, ln 3] -> q = [0.25, 0.75].
    # KL = 0.5 ln(0.5/0.25) + 0.5 ln(0.5/0.75) = ln 2 - 0.5 ln 3.
    # Centered cand = [-ln3/2, +ln3/2], centered ref = [0, 0], so |diff| = ln3/2 everywhere.
    ref = np.array([[0.0, 0.0]])
    cand = np.array([[0.0, math.log(3.0)]])
    result = logit_parity(ref, cand)
    assert result["kl_mean"] == pytest.approx(math.log(2.0) - 0.5 * math.log(3.0))
    assert result["max_abs_error"] == pytest.approx(math.log(3.0) / 2)
    assert result["rmse"] == pytest.approx(math.log(3.0) / 2)


def test_parity_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        logit_parity(np.zeros((2, 3)), np.zeros((2, 4)))
