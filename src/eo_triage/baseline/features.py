"""Spectral-rule features and a NumPy multinomial logistic regression (no torch, Python 3.10 safe).

The features are fixed, physically motivated dB statistics of the two polarisations over valid
pixels. The standardisation and the fitted weights come from the training rows only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.data import sar

VV_FRACTION_THRESHOLDS_DB = (-15.0, -18.0, -21.0)
VH_FRACTION_THRESHOLDS_DB = (-22.0, -25.0, -28.0)

FEATURE_NAMES = (
    "vv_frac_below_-15db",
    "vv_frac_below_-18db",
    "vv_frac_below_-21db",
    "vh_frac_below_-22db",
    "vh_frac_below_-25db",
    "vh_frac_below_-28db",
    "vv_mean_db",
    "vv_std_db",
    "vh_mean_db",
    "vh_std_db",
    "vv_minus_vh_mean_db",
)
N_FEATURES = len(FEATURE_NAMES)


def tile_features(linear: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
    """Spectral features of one (2, H, W) linear VV/VH tile over valid pixels (zeros if none)."""
    valid = sar.valid_mask(linear)
    if not bool(valid.any()):
        return np.zeros(N_FEATURES, dtype=np.float64)
    db = sar.to_db(linear)
    vv = db[0][valid].astype(np.float64)
    vh = db[1][valid].astype(np.float64)
    values: list[float] = [float(np.mean(vv < t)) for t in VV_FRACTION_THRESHOLDS_DB]
    values += [float(np.mean(vh < t)) for t in VH_FRACTION_THRESHOLDS_DB]
    values += [
        float(vv.mean()),
        float(vv.std()),
        float(vh.mean()),
        float(vh.std()),
        float((vv - vh).mean()),
    ]
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class LogisticModel:
    """Multinomial logistic regression on standardised features."""

    weights: npt.NDArray[np.float64]
    """(F, K) coefficients."""
    bias: npt.NDArray[np.float64]
    """(K,) intercepts."""
    mean: npt.NDArray[np.float64]
    """(F,) training-set feature means."""
    scale: npt.NDArray[np.float64]
    """(F,) training-set feature standard deviations (1.0 for constant features)."""

    def logits(self, features: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
        """Class logits, shape (N, K)."""
        x = _as_matrix(features)
        if x.shape[1] != self.weights.shape[0]:
            raise ValueError(f"expected {self.weights.shape[0]} features, got {x.shape[1]}")
        z = (x - self.mean) / self.scale
        return np.asarray(z @ self.weights + self.bias, dtype=np.float64)


def fit_logistic(
    features: npt.NDArray[np.floating[Any]],
    labels: npt.NDArray[np.integer[Any]],
    num_classes: int,
    *,
    l2: float = 1e-3,
    iters: int = 2000,
    lr: float = 0.5,
) -> LogisticModel:
    """Full-batch gradient descent on the L2-regularised softmax cross-entropy (deterministic).

    Weights start at zero. The L2 penalty applies to the weights, not to the bias.
    """
    x = _as_matrix(features)
    y = np.asarray(labels)
    if y.ndim != 1 or y.shape[0] != x.shape[0] or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("labels must be a 1-D integer array with one entry per row")
    if x.shape[0] == 0:
        raise ValueError("no training rows")
    if num_classes < 2 or int(y.min()) < 0 or int(y.max()) >= num_classes:
        raise ValueError("labels must lie in [0, num_classes)")
    if l2 < 0 or iters < 1 or lr <= 0:
        raise ValueError("l2 must be >= 0, iters >= 1 and lr > 0")

    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = (x - mean) / scale
    n, n_features = z.shape
    onehot = np.zeros((n, num_classes), dtype=np.float64)
    onehot[np.arange(n), y.astype(np.int64)] = 1.0

    weights = np.zeros((n_features, num_classes), dtype=np.float64)
    bias = np.zeros(num_classes, dtype=np.float64)
    for _ in range(iters):
        logits = z @ weights + bias
        logits = logits - logits.max(axis=1, keepdims=True)
        expd = np.exp(logits)
        probs = expd / expd.sum(axis=1, keepdims=True)
        grad = (probs - onehot) / n
        weights = weights - lr * (z.T @ grad + l2 * weights)
        bias = bias - lr * grad.sum(axis=0)
    return LogisticModel(weights=weights, bias=bias, mean=mean, scale=scale)


def _as_matrix(features: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float64]:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("expected a 2-D (N, F) feature matrix")
    return x
