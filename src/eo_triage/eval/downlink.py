"""Triage policy, pre-registered downlink byte accounting and the tau Pareto sweep.

Byte model (fixed before reading ``val_eval``, see ``docs/specs/s0-dataset-and-baseline.md`` 3):

- ``DISCARD`` (``discard_nominal_or_cloud``): ``DISCARD_BYTES`` (tile ID, timestamp, telemetry).
- ``ALERT`` (``compact_hazard_alert``): ``ALERT_BYTES`` (compact structured alert).
- ``RAW`` (``uncertain_downlink_raw``): the tile's own raw byte size.

A tile is escalated to ``RAW`` when its top confidence is strictly below ``tau``. Otherwise a
predicted hazard class yields ``ALERT`` and any other prediction yields ``DISCARD``.

Monotonicity note: the Pareto properties (missed-hazard and downlink-saved both non-increasing in
``tau``) hold when every raw tile is at least ``ALERT_BYTES`` large, because escalating an
``ALERT`` tile then never lowers the transmitted volume. Callers with smaller raw tiles should
not assume monotone curves.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from eo_triage.eval.metrics import _check_labels, _check_probs

DISCARD_BYTES: int = 64
ALERT_BYTES: int = 4096

DISCARD: str = "discard_nominal_or_cloud"
ALERT: str = "compact_hazard_alert"
RAW: str = "uncertain_downlink_raw"

_ACTION_NAMES: tuple[str, ...] = (DISCARD, ALERT, RAW)
_CODE_DISCARD = 0
_CODE_ALERT = 1
_CODE_RAW = 2
_CODE_OF: dict[str, int] = {name: code for code, name in enumerate(_ACTION_NAMES)}


def _validate_tau(tau: float) -> float:
    value = float(tau)
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"tau must lie in [0, 1], got {tau!r}")
    return value


def _hazard_array(hazard_classes: Sequence[int], num_classes: int) -> npt.NDArray[np.int64]:
    values = [int(c) for c in hazard_classes]
    for c in values:
        if not (0 <= c < num_classes):
            raise ValueError(f"hazard class {c} outside [0, {num_classes})")
    return np.array(sorted(set(values)), dtype=np.int64)


def _validate_raw_bytes(raw_bytes: npt.ArrayLike, n: int) -> npt.NDArray[np.int64]:
    arr = np.asarray(raw_bytes)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"raw_bytes must have shape ({n},), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"raw_bytes must be an integer array, got dtype {arr.dtype}")
    out = arr.astype(np.int64)
    if out.size and int(np.min(out)) < 0:
        raise ValueError("raw_bytes must be non-negative")
    return out


def _action_codes(
    probs: npt.NDArray[np.float64], hazard: npt.NDArray[np.int64], tau: float
) -> npt.NDArray[np.int64]:
    confidence = np.max(probs, axis=1)
    predicted = np.argmax(probs, axis=1)
    hazard_pred = np.isin(predicted, hazard)
    codes = np.where(hazard_pred, _CODE_ALERT, _CODE_DISCARD).astype(np.int64)
    return np.where(confidence < tau, _CODE_RAW, codes).astype(np.int64)


def _bytes_from_codes(
    codes: npt.NDArray[np.int64], raw: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64]:
    out = np.where(
        codes == _CODE_DISCARD,
        DISCARD_BYTES,
        np.where(codes == _CODE_ALERT, ALERT_BYTES, raw),
    )
    return out.astype(np.int64)


def actions(probs: npt.ArrayLike, hazard_classes: Sequence[int], tau: float) -> list[str]:
    """Per-tile triage action for probabilities ``(N, K)`` at threshold ``tau``.

    Confidence is the max probability and the prediction its argmax. ``c < tau`` escalates to
    ``RAW``; otherwise a predicted hazard class gives ``ALERT`` and anything else ``DISCARD``.
    ``tau == 0`` never escalates; ``tau`` outside ``[0, 1]`` raises ``ValueError``.
    """
    p = _check_probs(probs)
    hazard = _hazard_array(hazard_classes, p.shape[1])
    t = _validate_tau(tau)
    codes = _action_codes(p, hazard, t)
    return [_ACTION_NAMES[int(c)] for c in codes]


def downlink_bytes(actions: Sequence[str], raw_bytes: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """Bytes transmitted per tile: ``DISCARD`` 64, ``ALERT`` 4096, ``RAW`` the tile's raw size."""
    raw = _validate_raw_bytes(raw_bytes, len(actions))
    codes: list[int] = []
    for action in actions:
        if action not in _CODE_OF:
            raise ValueError(f"unknown action {action!r}")
        codes.append(_CODE_OF[action])
    return _bytes_from_codes(np.asarray(codes, dtype=np.int64), raw)


@dataclass(frozen=True)
class OperatingPoint:
    """Downlink and safety metrics for one threshold ``tau``.

    ``downlink_saved`` is ``1 - sum(bytes) / sum(raw)``. ``missed_hazard_rate`` counts hazard
    tiles discarded (lower is better). ``false_alert_rate`` counts non-hazard tiles alerted.
    ``escalation_rate`` is the fraction of tiles sent raw. ``hazard_recall_alert`` is the
    fraction of hazard tiles alerted (not escalated).
    """

    tau: float
    downlink_saved: float
    missed_hazard_rate: float
    false_alert_rate: float
    escalation_rate: float
    hazard_recall_alert: float


def operating_point(
    probs: npt.ArrayLike,
    targets: npt.ArrayLike,
    raw_bytes: npt.ArrayLike,
    hazard_classes: Sequence[int],
    tau: float,
) -> OperatingPoint:
    """Compute the :class:`OperatingPoint` at ``tau``.

    Raises ``ValueError`` when there are no hazard tiles, no non-hazard tiles, or zero total raw
    bytes, because the corresponding rates are undefined.
    """
    p = _check_probs(probs)
    n, num_classes = p.shape
    y = _check_labels(targets, n, num_classes, "targets")
    raw = _validate_raw_bytes(raw_bytes, n)
    hazard = _hazard_array(hazard_classes, num_classes)
    t = _validate_tau(tau)

    codes = _action_codes(p, hazard, t)
    transmitted = _bytes_from_codes(codes, raw)
    raw_total = int(np.sum(raw))
    if raw_total == 0:
        raise ValueError("total raw bytes is zero; downlink_saved is undefined")
    downlink_saved = 1.0 - int(np.sum(transmitted)) / raw_total

    is_hazard = np.isin(y, hazard)
    n_hazard = int(np.count_nonzero(is_hazard))
    n_nonhazard = n - n_hazard
    if n_hazard == 0:
        raise ValueError("no hazard tiles in targets; missed-hazard rate is undefined")
    if n_nonhazard == 0:
        raise ValueError("no non-hazard tiles in targets; false-alert rate is undefined")

    missed = int(np.count_nonzero(is_hazard & (codes == _CODE_DISCARD))) / n_hazard
    false_alert = int(np.count_nonzero(~is_hazard & (codes == _CODE_ALERT))) / n_nonhazard
    escalation = int(np.count_nonzero(codes == _CODE_RAW)) / n
    recall = int(np.count_nonzero(is_hazard & (codes == _CODE_ALERT))) / n_hazard
    return OperatingPoint(
        tau=t,
        downlink_saved=float(downlink_saved),
        missed_hazard_rate=float(missed),
        false_alert_rate=float(false_alert),
        escalation_rate=float(escalation),
        hazard_recall_alert=float(recall),
    )


def pareto_sweep(
    probs: npt.ArrayLike,
    targets: npt.ArrayLike,
    raw_bytes: npt.ArrayLike,
    hazard_classes: Sequence[int],
    taus: Sequence[float] | None = None,
) -> list[OperatingPoint]:
    """Operating points over ``taus`` sorted ascending.

    The default grid is ``{0.0, 1.0}`` plus every distinct max-confidence value. Evaluating at
    each distinct confidence covers every distinct escalation set reachable with ``tau`` in
    ``[0, 1]``, because ``c < tau`` changes only at confidence values.
    """
    p = _check_probs(probs)
    if taus is None:
        confidence = np.max(p, axis=1)
        grid = np.unique(np.concatenate([np.array([0.0, 1.0]), confidence]))
        tau_values = [float(v) for v in grid]
    else:
        tau_values = sorted({_validate_tau(v) for v in taus})
    return [operating_point(p, targets, raw_bytes, hazard_classes, t) for t in tau_values]


def best_saving_at_missed_cap(
    points: Sequence[OperatingPoint], cap: float
) -> OperatingPoint | None:
    """Point with the largest ``downlink_saved`` whose missed-hazard rate is at most ``cap``.

    Comparison is ``round(missed, 9) <= cap``. Ties on savings go to the smaller ``tau``.
    Returns ``None`` when no point qualifies.
    """
    qualifying = [pt for pt in points if round(pt.missed_hazard_rate, 9) <= cap]
    if not qualifying:
        return None
    return max(qualifying, key=lambda pt: (pt.downlink_saved, -pt.tau))


def area_under_risk_downlink(points: Sequence[OperatingPoint]) -> float:
    """Trapezoidal area of ``missed_hazard_rate`` as a function of ``downlink_saved``.

    Points are sorted by ``downlink_saved`` ascending with identical ``(downlink_saved,
    missed_hazard_rate)`` pairs removed. **Lower is better**: a curve with fewer missed hazards
    at every savings level has a smaller area. Areas are comparable only over the same savings
    range. A single distinct point gives 0.0. An empty sequence raises ``ValueError``.
    """
    if not points:
        raise ValueError("points must be non-empty")
    pairs = sorted({(pt.downlink_saved, pt.missed_hazard_rate) for pt in points})
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pairs, pairs[1:], strict=False):
        area += (x1 - x0) * (y0 + y1) / 2.0
    return float(area)
