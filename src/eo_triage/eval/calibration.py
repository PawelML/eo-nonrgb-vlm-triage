"""Post-hoc calibration and downlink-escalation threshold selection.

Everything here is fitted on ``cal_fit`` only (see ``AGENTS.md``, invariant 1). Only numpy and the
standard library are used.

- :func:`fit_temperature`: one scalar temperature, by golden-section search over ``log T``.
- :func:`fit_vector_scaling`: per-class scale and bias, by damped Newton with an L2 pull to the
  identity. The objective is convex, so the regularised optimum is unique.
- :func:`class_bias`: per-class mean predicted probability minus the empirical frequency.
- :func:`binomial_upper_bound`: one-sided Clopper-Pearson bound for a proportion.
- :func:`select_threshold`: the largest-saving tau whose missed-hazard bound meets a cap, under one
  of three bound rules (empirical, conformal, Clopper-Pearson).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.eval.downlink import OperatingPoint, pareto_sweep
from eo_triage.eval.metrics import _check_labels, _check_logits, _check_probs, softmax

_GOLDEN_RATIO_CONJUGATE = (math.sqrt(5.0) - 1.0) / 2.0
_BOUND_MARGIN = 1e-3
_CDF_TOLERANCE = 1e-12
_BOUND_DECIMALS = 12
_COUNT_TOLERANCE = 1e-6
_MAX_HALVINGS = 30
THRESHOLD_RULES: tuple[str, ...] = ("empirical", "conformal", "clopper_pearson")


def _log_sum_exp(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Row-wise log-sum-exp of an ``(N, K)`` array, stable for large magnitudes."""
    row_max = np.max(x, axis=1)
    return row_max + np.log(np.sum(np.exp(x - row_max[:, None]), axis=1))


def fit_temperature(
    logits: npt.ArrayLike,
    labels: npt.ArrayLike,
    *,
    log_bounds: tuple[float, float] = (-3.0, 3.0),
    tol: float = 1e-7,
) -> float:
    """Scalar temperature ``T > 0`` minimising the mean NLL of ``softmax(logits / T)``.

    The search runs over ``log T`` inside ``log_bounds`` (golden section, tolerance ``tol`` on
    ``log T``). Raises ``ValueError`` when the optimum lies within 1e-3 of a bound, which means the
    bounds are too narrow.
    """
    z = _check_logits(logits)
    n, k = z.shape
    y = _check_labels(labels, n, k, "labels")
    lo, hi = float(log_bounds[0]), float(log_bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"log_bounds must be finite with lo < hi, got {log_bounds!r}")
    if not tol > 0.0:
        raise ValueError(f"tol must be > 0, got {tol!r}")
    rows = np.arange(n)

    def mean_nll(log_t: float) -> float:
        scaled = z / math.exp(log_t)
        return float(np.mean(_log_sum_exp(scaled) - scaled[rows, y]))

    a, b = lo, hi
    c = b - _GOLDEN_RATIO_CONJUGATE * (b - a)
    d = a + _GOLDEN_RATIO_CONJUGATE * (b - a)
    fc, fd = mean_nll(c), mean_nll(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN_RATIO_CONJUGATE * (b - a)
            fc = mean_nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN_RATIO_CONJUGATE * (b - a)
            fd = mean_nll(d)

    best = 0.5 * (a + b)
    if best - lo < _BOUND_MARGIN:
        raise ValueError(f"optimal log T sits at the lower bound {lo}; widen log_bounds")
    if hi - best < _BOUND_MARGIN:
        raise ValueError(f"optimal log T sits at the upper bound {hi}; widen log_bounds")
    return float(math.exp(best))


@dataclass(frozen=True)
class VectorScaling:
    """Per-class affine map on logits: ``logits * scale + bias`` (broadcast over rows)."""

    scale: tuple[float, ...]
    bias: tuple[float, ...]

    def apply(self, logits: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Scaled logits of shape ``(N, K)``; ``K`` must match the fitted class count."""
        z = _check_logits(logits)
        if len(self.scale) != len(self.bias) or z.shape[1] != len(self.scale):
            raise ValueError(
                f"logits have K={z.shape[1]} classes but the map has {len(self.scale)}"
            )
        return z * np.asarray(self.scale, dtype=np.float64) + np.asarray(
            self.bias, dtype=np.float64
        )


def fit_vector_scaling(
    logits: npt.ArrayLike,
    labels: npt.ArrayLike,
    *,
    l2: float = 1e-2,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> VectorScaling:
    """Per-class ``(w, b)`` minimising ``mean NLL(softmax(z * w + b)) + l2 * (|w - 1|^2 + |b|^2)``.

    Damped Newton from ``w = 1, b = 0``; steps are halved (at most 30 times) until the objective
    decreases. Stops when the decrease is below ``tol``, after ``max_iter`` steps, or at machine
    precision. With ``M_i = (diag(p_i) - p_i p_i^T) / N``, the Hessian blocks are
    ``sum_i z_ik z_il M_i[k, l]``, ``sum_i z_ik M_i[k, l]`` and ``sum_i M_i[k, l]``.
    """
    z = _check_logits(logits)
    n, k = z.shape
    y = _check_labels(labels, n, k, "labels")
    if not (math.isfinite(l2) and l2 > 0.0):
        raise ValueError(f"l2 must be a finite value > 0, got {l2!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
    rows = np.arange(n)
    onehot = np.eye(k, dtype=np.float64)[y]
    diag = np.arange(k)
    anchor = np.concatenate([np.ones(k), np.zeros(k)])

    def objective(theta: npt.NDArray[np.float64]) -> float:
        s = z * theta[:k] + theta[k:]
        nll_mean = np.mean(_log_sum_exp(s) - s[rows, y])
        return float(nll_mean + l2 * np.sum((theta - anchor) ** 2))

    def gradient_and_hessian(
        theta: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        s = z * theta[:k] + theta[k:]
        p = softmax(s)
        resid = (p - onehot) / n
        grad = np.concatenate([np.sum(resid * z, axis=0), np.sum(resid, axis=0)])
        grad = grad + 2.0 * l2 * (theta - anchor)
        m = -np.einsum("nk,nl->nkl", p, p) / n
        m[:, diag, diag] += p / n
        h_ww = np.einsum("nk,nkl,nl->kl", z, m, z)
        h_wb = np.einsum("nk,nkl->kl", z, m)
        h_bb = np.sum(m, axis=0)
        hess = np.block([[h_ww, h_wb], [h_wb.T, h_bb]]) + 2.0 * l2 * np.eye(2 * k)
        return grad, hess

    theta = anchor.copy()
    value = objective(theta)
    for _ in range(max_iter):
        grad, hess = gradient_and_hessian(theta)
        direction = np.linalg.solve(hess, -grad)
        step = 1.0
        for _ in range(_MAX_HALVINGS + 1):
            candidate = theta + step * direction
            candidate_value = objective(candidate)
            if candidate_value < value:
                break
            step *= 0.5
        else:
            break
        decrease = value - candidate_value
        theta, value = candidate, candidate_value
        if decrease < tol:
            break

    return VectorScaling(
        scale=tuple(float(v) for v in theta[:k]),
        bias=tuple(float(v) for v in theta[k:]),
    )


def class_bias(probs: npt.ArrayLike, labels: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Per-class mean predicted probability minus the empirical class frequency (length K)."""
    p = _check_probs(probs)
    n, k = p.shape
    y = _check_labels(labels, n, k, "labels")
    frequency = np.bincount(y, minlength=k).astype(np.float64) / n
    return np.asarray(p.mean(axis=0) - frequency, dtype=np.float64)


def _binomial_cdf(successes: int, trials: int, p: float) -> float:
    """``P(X <= successes)`` for ``X ~ Binomial(trials, p)``, summed in log space."""
    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_terms = [
        math.lgamma(trials + 1)
        - math.lgamma(j + 1)
        - math.lgamma(trials - j + 1)
        + j * log_p
        + (trials - j) * log_q
        for j in range(successes + 1)
    ]
    top = max(log_terms)
    return math.exp(top + math.log(sum(math.exp(t - top) for t in log_terms)))


def binomial_upper_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound on a proportion with ``k`` successes in ``n`` trials.

    Returns the ``p`` with ``P(X <= k | n, p) = 1 - confidence`` (found by bisection to 1e-12,
    returning the feasible upper end). Returns 1.0 when ``k == n``.
    """
    successes, trials = int(k), int(n)
    level = float(confidence)
    if trials < 1:
        raise ValueError(f"n must be >= 1, got {n!r}")
    if not 0 <= successes <= trials:
        raise ValueError(f"k must lie in [0, n], got k={k!r}, n={n!r}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence!r}")
    if successes == trials:
        return 1.0

    alpha = 1.0 - level
    lo, hi = 0.0, 1.0
    while hi - lo > _CDF_TOLERANCE:
        mid = 0.5 * (lo + hi)
        if _binomial_cdf(successes, trials, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass(frozen=True)
class Threshold:
    """Result of :func:`select_threshold`. Fields are ``None`` when no tau meets the cap."""

    rule: str
    cap: float
    tau: float | None
    missed_count: int | None
    hazard_count: int
    bound: float | None
    point: OperatingPoint | None


def _rule_bound(rule: str, missed: int, hazard_count: int, confidence: float) -> float:
    if rule == "empirical":
        return missed / hazard_count
    if rule == "conformal":
        return (missed + 1) / (hazard_count + 1)
    return binomial_upper_bound(missed, hazard_count, confidence)


def select_threshold(
    probs: npt.ArrayLike,
    labels: npt.ArrayLike,
    raw_bytes: npt.ArrayLike,
    hazard_classes: Sequence[int],
    cap: float,
    rule: str,
    *,
    confidence: float = 0.95,
) -> Threshold:
    """Largest-saving operating point whose missed-hazard bound is at most ``cap``.

    Candidates are the points of :func:`pareto_sweep` on the fitting data. With ``k`` missed
    hazard tiles out of ``n_h`` hazard tiles, the bound is ``k / n_h`` (``"empirical"``),
    ``(k + 1) / (n_h + 1)`` (``"conformal"``) or the Clopper-Pearson upper bound at ``confidence``
    (``"clopper_pearson"``). The bound is rounded to 12 decimals before comparison. Ties on savings
    go to the smaller tau.
    """
    if rule not in THRESHOLD_RULES:
        raise ValueError(f"rule must be one of {THRESHOLD_RULES}, got {rule!r}")
    if not 0.0 < cap < 1.0:
        raise ValueError(f"cap must lie in (0, 1), got {cap!r}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence!r}")
    p = _check_probs(probs)
    y = _check_labels(labels, p.shape[0], p.shape[1], "labels")
    hazard = sorted({int(c) for c in hazard_classes})
    hazard_count = int(np.count_nonzero(np.isin(y, hazard)))

    admissible: list[tuple[OperatingPoint, int, float]] = []
    for point in pareto_sweep(p, y, raw_bytes, hazard_classes):
        missed_float = point.missed_hazard_rate * hazard_count
        missed = round(missed_float)
        if abs(missed_float - missed) > _COUNT_TOLERANCE:
            raise RuntimeError(f"missed-hazard count {missed_float!r} is not an integer")
        bound = round(_rule_bound(rule, missed, hazard_count, confidence), _BOUND_DECIMALS)
        if bound <= cap:
            admissible.append((point, missed, bound))

    if not admissible:
        return Threshold(rule, cap, None, None, hazard_count, None, None)
    point, missed, bound = max(admissible, key=lambda item: (item[0].downlink_saved, -item[0].tau))
    return Threshold(rule, cap, point.tau, missed, hazard_count, bound, point)


VARIANTS: tuple[str, ...] = ("raw", "recalibrated")


def frozen_probs(
    recalibration: Mapping[str, Any], logits: npt.ArrayLike, variant: str
) -> npt.NDArray[np.float64]:
    """Probabilities of one frozen S3 variant (`artifacts/s3/frozen_fit.json` row record).

    Logits are centred per tile first (vLLM rows store log-probabilities, which differ from eager
    logits by a per-tile constant). ``raw`` is the softmax at T = 1; ``recalibrated`` applies the
    row's frozen temperature or vector scaling.
    """
    z = _check_logits(logits)
    z = z - z.mean(axis=1, keepdims=True)
    if variant == "raw":
        return softmax(z)
    if variant != "recalibrated":
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    method = recalibration["method"]
    if method == "temperature":
        return softmax(z, float(recalibration["temperature"]))
    if method == "vector_scaling":
        record = recalibration["vector_scaling"]
        mapping = VectorScaling(
            scale=tuple(float(v) for v in record["scale"]),
            bias=tuple(float(v) for v in record["bias"]),
        )
        return softmax(mapping.apply(z))
    raise ValueError(f"unknown calibration method {method!r}")
