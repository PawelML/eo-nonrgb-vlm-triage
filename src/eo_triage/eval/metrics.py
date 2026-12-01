"""Classification and calibration metrics computed from logits or probabilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

_PROB_ROW_TOLERANCE = 1e-6
_NLL_FLOOR = 1e-12


def _check_temperature(temperature: float) -> float:
    value = float(temperature)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"temperature must be a finite value > 0, got {temperature!r}")
    return value


def _check_logits(logits: npt.ArrayLike) -> npt.NDArray[np.float64]:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"logits must have shape (N, K), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("logits must contain at least one sample")
    if arr.shape[1] < 2:
        raise ValueError(f"logits must have K >= 2 classes, got K={arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits must be finite")
    return arr


def _check_probs(probs: npt.ArrayLike) -> npt.NDArray[np.float64]:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"probs must have shape (N, K), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("probs must contain at least one sample")
    if arr.shape[1] < 2:
        raise ValueError(f"probs must have K >= 2 classes, got K={arr.shape[1]}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("probs must be finite and non-negative")
    if not np.allclose(arr.sum(axis=1), 1.0, atol=_PROB_ROW_TOLERANCE):
        raise ValueError("each row of probs must sum to 1")
    return arr


def _check_labels(
    labels: npt.ArrayLike, n: int, num_classes: int, name: str
) -> npt.NDArray[np.int64]:
    arr = np.asarray(labels)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be an integer array, got dtype {arr.dtype}")
    out = arr.astype(np.int64)
    if out.size and (int(np.min(out)) < 0 or int(np.max(out)) >= num_classes):
        raise ValueError(f"{name} values must lie in [0, {num_classes})")
    return out


def softmax(logits: npt.ArrayLike, temperature: float = 1.0) -> npt.NDArray[np.float64]:
    """Row-wise softmax of ``logits / temperature``, computed stably by subtracting the row max."""
    t = _check_temperature(temperature)
    arr = _check_logits(logits) / t
    shifted = arr - arr.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def ece(
    confidence: npt.ArrayLike,
    correct: npt.ArrayLike,
    *,
    adaptive: bool,
    bins: int = 15,
) -> float:
    """Expected calibration error.

    ``adaptive=False`` uses uniform-width bins with edges at k/bins; a confidence ``c`` falls in
    bin ``searchsorted(edges, c, side="left")`` so that ``c == 1/bins`` lands in bin 0 and
    ``c == 1.0`` in the last bin. ``adaptive=True`` splits the stable-sorted confidences into
    ``bins`` equal-mass groups. In both cases the score is
    ``sum_b |sum_{i in b} (correct_i - confidence_i)| / N`` over the non-empty bins.
    """
    conf = np.asarray(confidence, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if conf.ndim != 1 or corr.ndim != 1:
        raise ValueError("confidence and correct must be one-dimensional")
    if conf.shape != corr.shape:
        raise ValueError(f"length mismatch: confidence {conf.shape} vs correct {corr.shape}")
    n = conf.shape[0]
    if n == 0:
        raise ValueError("ECE requires at least one sample")
    if not np.all(np.isfinite(conf)) or np.any(conf < 0.0) or np.any(conf > 1.0):
        raise ValueError("confidence values must be finite and within [0, 1]")
    if not np.all((corr == 0.0) | (corr == 1.0)):
        raise ValueError("correct must contain only 0/1 or booleans")
    if bins < 1:
        raise ValueError("bins must be >= 1")

    bin_id = np.empty(n, dtype=np.int64)
    if adaptive:
        groups = np.array_split(np.argsort(conf, kind="stable"), bins)
        for k, group in enumerate(groups):
            bin_id[group] = k
    else:
        edges = np.arange(1, bins + 1, dtype=np.float64) / bins
        bin_id = np.searchsorted(edges, conf, side="left").astype(np.int64)

    sums = np.bincount(bin_id, weights=corr - conf, minlength=bins)
    return float(np.abs(sums).sum() / n)


def brier(probs: npt.ArrayLike, targets: npt.ArrayLike) -> float:
    """Multi-class Brier score: mean over samples of ``sum_k (p_k - onehot_k)^2``."""
    p = _check_probs(probs)
    y = _check_labels(targets, p.shape[0], p.shape[1], "targets")
    onehot = np.eye(p.shape[1], dtype=np.float64)[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def nll(probs: npt.ArrayLike, targets: npt.ArrayLike) -> float:
    """Mean negative log-likelihood of the target class, with probabilities floored at 1e-12."""
    p = _check_probs(probs)
    y = _check_labels(targets, p.shape[0], p.shape[1], "targets")
    p_target = p[np.arange(p.shape[0]), y]
    return float(np.mean(-np.log(np.maximum(p_target, _NLL_FLOOR))))


def confusion_matrix(
    predictions: npt.ArrayLike, targets: npt.ArrayLike, num_classes: int
) -> npt.NDArray[np.int64]:
    """Confusion matrix with rows = truth and columns = prediction."""
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    preds = np.asarray(predictions)
    if preds.ndim != 1:
        raise ValueError("predictions must be one-dimensional")
    y = _check_labels(targets, preds.shape[0], num_classes, "targets")
    pr = _check_labels(preds, preds.shape[0], num_classes, "predictions")
    flat = y * num_classes + pr
    counts = np.bincount(flat, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes).astype(np.int64)


def per_class_recall(
    predictions: npt.ArrayLike, targets: npt.ArrayLike, num_classes: int
) -> list[float | None]:
    """Recall per class; ``None`` for a class with no ground-truth support."""
    cm = confusion_matrix(predictions, targets, num_classes)
    support = cm.sum(axis=1)
    diag = np.diag(cm)
    return [
        None if int(support[k]) == 0 else float(diag[k]) / float(support[k])
        for k in range(num_classes)
    ]


def macro_f1(predictions: npt.ArrayLike, targets: npt.ArrayLike, num_classes: int) -> float:
    """Macro-averaged F1 over classes that appear in targets or predictions.

    A class with neither support nor predictions is skipped. Per class,
    ``F1 = 2*TP / (2*TP + FP + FN)``.
    """
    cm = confusion_matrix(predictions, targets, num_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    present = (cm.sum(axis=0) + cm.sum(axis=1)) > 0
    f1 = 2.0 * tp[present] / (2.0 * tp[present] + fp[present] + fn[present])
    return float(np.mean(f1))


@dataclass(frozen=True)
class ClassificationReport:
    """Summary of accuracy, F1, per-class recall, calibration and the confusion matrix."""

    n: int
    accuracy: float
    macro_f1: float
    per_class_recall: tuple[float | None, ...]
    ece_uniform: float
    ece_adaptive: float
    brier: float
    nll: float
    confusion: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable representation (lists instead of tuples)."""
        return {
            "n": self.n,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "per_class_recall": list(self.per_class_recall),
            "ece_uniform": self.ece_uniform,
            "ece_adaptive": self.ece_adaptive,
            "brier": self.brier,
            "nll": self.nll,
            "confusion": [list(row) for row in self.confusion],
        }


def classification_report(
    logits: npt.ArrayLike,
    targets: npt.ArrayLike,
    temperature: float = 1.0,
) -> ClassificationReport:
    """Full report; prediction is the argmax probability and confidence is the max probability."""
    probs = softmax(logits, temperature)
    n, num_classes = probs.shape
    y = _check_labels(targets, n, num_classes, "targets")
    predictions = np.argmax(probs, axis=1).astype(np.int64)
    confidence = np.max(probs, axis=1)
    correct = predictions == y
    cm = confusion_matrix(predictions, y, num_classes)
    return ClassificationReport(
        n=n,
        accuracy=float(np.mean(correct)),
        macro_f1=macro_f1(predictions, y, num_classes),
        per_class_recall=tuple(per_class_recall(predictions, y, num_classes)),
        ece_uniform=ece(confidence, correct, adaptive=False, bins=15),
        ece_adaptive=ece(confidence, correct, adaptive=True, bins=15),
        brier=brier(probs, y),
        nll=nll(probs, y),
        confusion=tuple(tuple(int(v) for v in row) for row in cm),
    )
