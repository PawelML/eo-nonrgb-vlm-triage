"""Two-threshold triage policy and its Clopper-Pearson threshold fitting.

Per tile, with ``p_hazard`` the summed probability of the hazard classes and ``p_clear`` the summed
probability of the remaining classes:

- ``DISCARD`` (``DISCARD_BYTES``) when ``p_clear >= tau_discard``;
- otherwise ``ALERT`` (``ALERT_BYTES``) when ``p_hazard >= tau_alert``;
- otherwise ``RAW`` (the tile's own raw bytes).

``DISCARD`` takes precedence. Byte accounting and the operating-point metrics follow
:mod:`eo_triage.eval.downlink`. A threshold above every value never fires, so the fitting sentinel
``nextafter(1.0, 2.0)`` means "nothing is discarded" or "nothing is alerted";
:func:`two_threshold_point` accepts it, so a frozen pair can always be applied to new data.

:func:`select_two_thresholds` fits both thresholds on the data it is given (``cal_fit`` only, by
convention, see ``AGENTS.md`` invariant 1):

1. ``tau_discard`` is the smallest candidate whose one-sided Clopper-Pearson bound on the
   missed-hazard rate (over all hazard tiles) is at most ``missed_cap``.
2. ``tau_alert`` is, given ``tau_discard``, the smallest candidate whose bound on the false-alert
   rate (over all non-hazard tiles) is at most ``false_alert_cap``.

Only numpy and the standard library are used, plus the existing ``eo_triage`` evaluation modules.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from eo_triage.eval.calibration import binomial_upper_bound
from eo_triage.eval.downlink import (
    _CODE_ALERT,
    _CODE_DISCARD,
    _CODE_RAW,
    OperatingPoint,
    _bytes_from_codes,
    _hazard_array,
    _validate_raw_bytes,
    _validate_tau,
)
from eo_triage.eval.metrics import _check_labels, _check_probs

_BOUND_DECIMALS: int = 12
_NEVER: float = math.nextafter(1.0, 2.0)


@dataclass(frozen=True)
class TwoThresholds:
    """Result of :func:`select_two_thresholds`.

    ``tau_discard`` and ``tau_alert`` are ``None`` when no candidate meets its cap. The fitted
    ``tau_discard`` may be the sentinel ``nextafter(1.0, 2.0)`` (nothing discarded). Missed-hazard
    fields are ``None`` when ``tau_discard`` is ``None``. False-alert fields and ``point`` are
    ``None`` when ``tau_alert`` is ``None``.
    """

    missed_cap: float
    false_alert_cap: float
    confidence: float
    tau_discard: float | None
    tau_alert: float | None
    missed_count: int | None
    false_alert_count: int | None
    hazard_count: int
    nonhazard_count: int
    missed_bound: float | None
    false_alert_bound: float | None
    point: OperatingPoint | None


@dataclass(frozen=True)
class _Prepared:
    """Validated inputs with the per-tile class masses computed once."""

    n: int
    p_clear: npt.NDArray[np.float64]
    p_hazard: npt.NDArray[np.float64]
    is_hazard: npt.NDArray[np.bool_]
    raw: npt.NDArray[np.int64]


def _prepare(
    probs: npt.ArrayLike,
    targets: npt.ArrayLike,
    raw_bytes: npt.ArrayLike,
    hazard_classes: Sequence[int],
) -> _Prepared:
    p = _check_probs(probs)
    n, num_classes = p.shape
    y = _check_labels(targets, n, num_classes, "targets")
    raw = _validate_raw_bytes(raw_bytes, n)
    hazard = _hazard_array(hazard_classes, num_classes)
    clear = np.setdiff1d(np.arange(num_classes, dtype=np.int64), hazard)
    p_hazard = np.sum(p[:, hazard], axis=1)
    p_clear = np.sum(p[:, clear], axis=1)
    return _Prepared(
        n=n,
        p_clear=p_clear,
        p_hazard=p_hazard,
        is_hazard=np.isin(y, hazard),
        raw=raw,
    )


def _codes(prep: _Prepared, tau_discard: float, tau_alert: float) -> npt.NDArray[np.int64]:
    discard = prep.p_clear >= tau_discard
    alert = ~discard & (prep.p_hazard >= tau_alert)
    codes = np.where(discard, _CODE_DISCARD, np.where(alert, _CODE_ALERT, _CODE_RAW))
    return codes.astype(np.int64)


def _point(prep: _Prepared, tau_discard: float, tau_alert: float) -> OperatingPoint:
    """Operating point of the policy; mirrors :func:`downlink.operating_point` exactly."""
    raw_total = int(np.sum(prep.raw))
    if raw_total == 0:
        raise ValueError("total raw bytes is zero; downlink_saved is undefined")
    n_hazard = int(np.count_nonzero(prep.is_hazard))
    n_nonhazard = prep.n - n_hazard
    if n_hazard == 0:
        raise ValueError("no hazard tiles in targets; missed-hazard rate is undefined")
    if n_nonhazard == 0:
        raise ValueError("no non-hazard tiles in targets; false-alert rate is undefined")

    codes = _codes(prep, tau_discard, tau_alert)
    transmitted = _bytes_from_codes(codes, prep.raw)
    downlink_saved = 1.0 - int(np.sum(transmitted)) / raw_total

    hazard = prep.is_hazard
    missed = int(np.count_nonzero(hazard & (codes == _CODE_DISCARD))) / n_hazard
    false_alert = int(np.count_nonzero(~hazard & (codes == _CODE_ALERT))) / n_nonhazard
    escalation = int(np.count_nonzero(codes == _CODE_RAW)) / prep.n
    recall = int(np.count_nonzero(hazard & (codes == _CODE_ALERT))) / n_hazard
    return OperatingPoint(
        tau=float(tau_discard),
        downlink_saved=float(downlink_saved),
        missed_hazard_rate=float(missed),
        false_alert_rate=float(false_alert),
        escalation_rate=float(escalation),
        hazard_recall_alert=float(recall),
    )


def two_threshold_point(
    probs: npt.ArrayLike,
    targets: npt.ArrayLike,
    raw_bytes: npt.ArrayLike,
    hazard_classes: Sequence[int],
    tau_discard: float,
    tau_alert: float,
) -> OperatingPoint:
    """Operating point of the two-threshold policy (see the module docstring).

    ``tau`` in the result is ``tau_discard``. Raises ``ValueError`` for thresholds outside
    ``[0, 1]`` (the fitting sentinel ``nextafter(1.0, 2.0)`` is allowed), when there are no hazard
    tiles, no non-hazard tiles, or zero total raw bytes.
    """
    t_discard = _validate_threshold(tau_discard)
    t_alert = _validate_threshold(tau_alert)
    return _point(_prepare(probs, targets, raw_bytes, hazard_classes), t_discard, t_alert)


def _validate_threshold(tau: float) -> float:
    value = float(tau)
    if value == _NEVER:
        return value
    return _validate_tau(value)


def _check_open_unit(name: str, value: float) -> float:
    out = float(value)
    if not (math.isfinite(out) and 0.0 < out < 1.0):
        raise ValueError(f"{name} must lie in (0, 1), got {value!r}")
    return out


def _bound(missed: int, n: int, confidence: float) -> float:
    return round(binomial_upper_bound(missed, n, confidence), _BOUND_DECIMALS)


def _with_sentinel(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Sorted candidates followed by a threshold above all of them (never fires).

    The sentinel is ``nextafter(1.0, 2.0)`` for the usual ``[0, 1]`` probabilities.
    """
    top = max(1.0, float(values[-1])) if values.size else 1.0
    return np.append(values, math.nextafter(top, 2.0))


def _first_qualifying(
    counts: npt.NDArray[np.int64], n: int, cap: float, confidence: float
) -> int | None:
    """Smallest index whose bound meets ``cap``; ``counts`` are non-increasing in the index.

    The bound is non-decreasing in the count, so the qualifying indices form a suffix and a binary
    search finds its start.
    """

    def qualifies(index: int) -> bool:
        return _bound(int(counts[index]), n, confidence) <= cap

    last = counts.shape[0] - 1
    if not qualifies(last):
        return None
    lo, hi = 0, last
    while lo < hi:
        mid = (lo + hi) // 2
        if qualifies(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def select_two_thresholds(
    probs: npt.ArrayLike,
    targets: npt.ArrayLike,
    raw_bytes: npt.ArrayLike,
    hazard_classes: Sequence[int],
    missed_cap: float,
    false_alert_cap: float,
    *,
    confidence: float = 0.95,
) -> TwoThresholds:
    """Fit ``tau_discard`` then ``tau_alert`` under the two Clopper-Pearson caps.

    Candidates are the distinct ``p_clear`` values (for ``tau_discard``) and the distinct
    ``p_hazard`` values of the tiles not discarded (for ``tau_alert``), each followed by the
    never-firing sentinel. Counts come from sorted arrays and ``searchsorted``. The bound is the
    one-sided Clopper-Pearson upper bound at ``confidence``, rounded to 12 decimals before the cap
    comparison. The missed-hazard bound uses all hazard tiles as denominator, and the false-alert
    bound uses all non-hazard tiles. Raises ``ValueError`` for caps or confidence outside
    ``(0, 1)``, for an empty hazard or non-hazard class, or for zero total raw bytes.
    """
    cap_missed = _check_open_unit("missed_cap", missed_cap)
    cap_false = _check_open_unit("false_alert_cap", false_alert_cap)
    level = _check_open_unit("confidence", confidence)
    prep = _prepare(probs, targets, raw_bytes, hazard_classes)

    if int(np.sum(prep.raw)) == 0:
        raise ValueError("total raw bytes is zero; downlink_saved is undefined")
    n_hazard = int(np.count_nonzero(prep.is_hazard))
    n_nonhazard = prep.n - n_hazard
    if n_hazard == 0:
        raise ValueError("no hazard tiles in targets; missed-hazard rate is undefined")
    if n_nonhazard == 0:
        raise ValueError("no non-hazard tiles in targets; false-alert rate is undefined")

    def unfitted(tau_discard: float | None) -> TwoThresholds:
        return TwoThresholds(
            missed_cap=cap_missed,
            false_alert_cap=cap_false,
            confidence=level,
            tau_discard=tau_discard,
            tau_alert=None,
            missed_count=None,
            false_alert_count=None,
            hazard_count=n_hazard,
            nonhazard_count=n_nonhazard,
            missed_bound=None,
            false_alert_bound=None,
            point=None,
        )

    # Step 1: tau_discard. Hazard tiles discarded at t are those with p_clear >= t.
    d_candidates = _with_sentinel(np.unique(prep.p_clear))
    hazard_clear_sorted = np.sort(prep.p_clear[prep.is_hazard])
    hazard_discarded_at = np.searchsorted(hazard_clear_sorted, d_candidates, side="left")
    missed_all = (n_hazard - hazard_discarded_at).astype(np.int64)
    d_index = _first_qualifying(missed_all, n_hazard, cap_missed, level)
    if d_index is None:
        return unfitted(None)
    tau_discard = float(d_candidates[d_index])
    missed_count = int(missed_all[d_index])
    missed_bound = _bound(missed_count, n_hazard, level)

    # Step 2: tau_alert among the tiles not discarded. Non-hazard alerts at t: p_hazard >= t.
    kept = prep.p_clear < tau_discard
    a_candidates = _with_sentinel(np.unique(prep.p_hazard[kept]))
    nonhazard_kept_sorted = np.sort(prep.p_hazard[kept & ~prep.is_hazard])
    false_all = (
        nonhazard_kept_sorted.shape[0]
        - np.searchsorted(nonhazard_kept_sorted, a_candidates, side="left")
    ).astype(np.int64)
    a_index = _first_qualifying(false_all, n_nonhazard, cap_false, level)
    if a_index is None:
        return TwoThresholds(
            missed_cap=cap_missed,
            false_alert_cap=cap_false,
            confidence=level,
            tau_discard=tau_discard,
            tau_alert=None,
            missed_count=missed_count,
            false_alert_count=None,
            hazard_count=n_hazard,
            nonhazard_count=n_nonhazard,
            missed_bound=missed_bound,
            false_alert_bound=None,
            point=None,
        )
    tau_alert = float(a_candidates[a_index])
    false_count = int(false_all[a_index])
    false_bound = _bound(false_count, n_nonhazard, level)

    return TwoThresholds(
        missed_cap=cap_missed,
        false_alert_cap=cap_false,
        confidence=level,
        tau_discard=tau_discard,
        tau_alert=tau_alert,
        missed_count=missed_count,
        false_alert_count=false_count,
        hazard_count=n_hazard,
        nonhazard_count=n_nonhazard,
        missed_bound=missed_bound,
        false_alert_bound=false_bound,
        point=_point(prep, tau_discard, tau_alert),
    )
