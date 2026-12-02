"""The S0 evaluator, shared by every gate (Rule 5, like-for-like): lockfile alignment of saved
logits, classification / calibration metrics, the downlink Pareto sweep, transfer of the `cal_fit`
threshold to `val_eval`, and tile-level / event-cluster bootstrap CIs.

Moved unchanged from `benchmarks/scripts/score_s0.py` so later gates score with the same code.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.data import taxonomy
from eo_triage.eval import downlink
from eo_triage.eval.bootstrap import bootstrap_ci
from eo_triage.eval.metrics import classification_report, ece, softmax
from eo_triage.provenance import command_line, git_commit, portable, sha256_file

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
CAPS = (0.01, 0.02, 0.05)
TAU_GRID = tuple(round(i / 100, 2) for i in range(101))
RESAMPLES = 1000
SEED = 0

Array = npt.NDArray[Any]


def locked_labels(lock: dict[str, Any], split: str) -> tuple[list[str], Array]:
    samples = lock["splits"][split]["samples"]
    return [s[0] for s in samples], np.asarray([s[4] for s in samples], dtype=np.int64)


def locked_events(lock: dict[str, Any], split: str) -> list[str]:
    return [str(s[3]) for s in lock["splits"][split]["samples"]]


def _alignment_order(
    ids: Array, labels: Array | None, lock: dict[str, Any], split: str
) -> npt.NDArray[np.int64]:
    want_ids, want_labels = locked_labels(lock, split)
    if ids.ndim != 1:
        raise ValueError(f"{split}: sample IDs must be one-dimensional")
    index = {str(sample_id): i for i, sample_id in enumerate(ids)}
    if len(index) != len(ids) or len(ids) != len(want_ids) or set(index) != set(want_ids):
        raise ValueError(f"{split}: logits do not cover exactly the locked samples")
    order = np.asarray([index[s] for s in want_ids], dtype=np.int64)
    if labels is not None and (
        labels.shape != want_labels.shape
        or not np.array_equal(np.asarray(labels, dtype=np.int64)[order], want_labels)
    ):
        raise ValueError(f"{split}: labels differ from the lockfile")
    return order


def checked_logits(logits: Array, n: int) -> npt.NDArray[np.float64]:
    expected = (n, len(taxonomy.CLASSES))
    if logits.shape != expected:
        raise ValueError(f"logits must have shape {expected}, got {logits.shape}")
    if np.iscomplexobj(logits):
        raise ValueError("logits must be real and finite")
    result = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("logits must be finite")
    return result


def aligned(
    ids: Array, labels: Array, logits: Array, lock: dict[str, Any], split: str
) -> npt.NDArray[np.float64]:
    """Logits in locked sample order, after checking the IDs and labels against the lockfile."""
    order = _alignment_order(ids, labels, lock, split)
    return checked_logits(logits, len(order))[order]


def raw_bytes(n: int) -> npt.NDArray[np.int64]:
    return np.full(n, taxonomy.RAW_TILE_BYTES, dtype=np.int64)


def point_dict(point: downlink.OperatingPoint | None) -> dict[str, float] | None:
    return None if point is None else {k: float(v) for k, v in vars(point).items()}


def split_metrics(probs: npt.NDArray[np.float64], labels: Array, logits_t: Any) -> dict[str, Any]:
    report = classification_report(logits_t[0], labels, logits_t[1]).to_dict()
    curve = downlink.pareto_sweep(probs, labels, raw_bytes(len(labels)), taxonomy.HAZARD)
    grid = downlink.pareto_sweep(
        probs, labels, raw_bytes(len(labels)), taxonomy.HAZARD, taus=TAU_GRID
    )
    return {
        **report,
        "hazard_recall_any_class": float(
            np.mean(
                np.isin(np.argmax(probs, axis=1)[np.isin(labels, taxonomy.HAZARD)], taxonomy.HAZARD)
            )
        ),
        "area_under_risk_downlink": downlink.area_under_risk_downlink(curve),
        "pareto_grid": [point_dict(p) for p in grid],
        "oracle_best_at_cap": {
            str(cap): point_dict(downlink.best_saving_at_missed_cap(curve, cap)) for cap in CAPS
        },
        "_curve": curve,
    }


def statistic(
    probs: npt.NDArray[np.float64], labels: Array, name: str, tau: float | None = None
) -> Callable[[npt.NDArray[np.int64]], float]:
    def stat(idx: npt.NDArray[np.int64]) -> float:
        p, y = probs[idx], labels[idx]
        pred = np.argmax(p, axis=1)
        if name == "accuracy":
            return float(np.mean(pred == y))
        if name == "macro_f1":
            from eo_triage.eval.metrics import macro_f1

            return macro_f1(pred, y, p.shape[1])
        if name == "ece_uniform":
            return ece(np.max(p, axis=1), (pred == y).astype(float), adaptive=False)
        if name == "brier":
            onehot = np.eye(p.shape[1])[y]
            return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
        if name == "nll":
            return float(np.mean(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12))))
        if name == "hazard_recall":
            hazard = np.isin(y, taxonomy.HAZARD)
            if not hazard.any():
                raise ValueError("no hazard tiles in this resample")
            return float(np.mean(np.isin(pred[hazard], taxonomy.HAZARD)))
        assert tau is not None
        point = downlink.operating_point(p, y, raw_bytes(len(y)), taxonomy.HAZARD, tau)
        return float(getattr(point, name))

    return stat


def score_row(
    name: str,
    cal: tuple[npt.NDArray[np.float64], float],
    val: tuple[npt.NDArray[np.float64], float],
    lock: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Metrics for one row; returns (artifact section, internals for paired comparisons)."""
    _, cal_labels = locked_labels(lock, "cal_fit")
    _, val_labels = locked_labels(lock, "val_eval")
    val_events = locked_events(lock, "val_eval")
    cal_probs = softmax(cal[0], cal[1])
    val_probs = softmax(val[0], val[1])
    cal_m = split_metrics(cal_probs, cal_labels, cal)
    val_m = split_metrics(val_probs, val_labels, val)
    cal_curve = cal_m.pop("_curve")
    val_m.pop("_curve")

    transfer: dict[str, Any] = {}
    taus: dict[str, float | None] = {}
    for cap in CAPS:
        chosen = downlink.best_saving_at_missed_cap(cal_curve, cap)
        if chosen is None:
            transfer[str(cap)] = None
            taus[str(cap)] = None
            continue
        on_val = downlink.operating_point(
            val_probs, val_labels, raw_bytes(len(val_labels)), taxonomy.HAZARD, chosen.tau
        )
        cis = {
            field: bootstrap_ci(
                statistic(val_probs, val_labels, field, chosen.tau),
                len(val_labels),
                resamples=RESAMPLES,
                seed=SEED,
            )
            for field in ("downlink_saved", "missed_hazard_rate", "false_alert_rate")
        }
        event_cis = {
            field: bootstrap_ci(
                statistic(val_probs, val_labels, field, chosen.tau),
                len(val_labels),
                resamples=RESAMPLES,
                seed=SEED,
                clusters=val_events,
            )
            for field in ("downlink_saved", "missed_hazard_rate", "false_alert_rate")
        }
        transfer[str(cap)] = {
            "tau_from_cal_fit": chosen.tau,
            "cal_fit": point_dict(chosen),
            "val_eval": point_dict(on_val),
            "val_eval_ci95": {k: list(v) for k, v in cis.items()},
            "val_eval_ci95_event_cluster": {k: list(v) for k, v in event_cis.items()},
            "cap_held_on_val_eval": on_val.missed_hazard_rate <= cap + 1e-12,
        }
        taus[str(cap)] = chosen.tau

    val_cis = {
        field: list(
            bootstrap_ci(
                statistic(val_probs, val_labels, field),
                len(val_labels),
                resamples=RESAMPLES,
                seed=SEED,
            )
        )
        for field in ("accuracy", "macro_f1", "ece_uniform", "brier", "nll")
    }
    val_event_cis = {
        field: list(
            bootstrap_ci(
                statistic(val_probs, val_labels, field),
                len(val_labels),
                resamples=RESAMPLES,
                seed=SEED,
                clusters=val_events,
            )
        )
        for field in ("accuracy", "macro_f1", "ece_uniform", "brier", "nll", "hazard_recall")
    }
    section = {
        "temperature": cal[1],
        "cal_fit": cal_m,
        "val_eval": {**val_m, "ci95": val_cis, "ci95_event_cluster": val_event_cis},
        "cal_fit_tau_operating_points": transfer,
    }
    return section, {"probs": val_probs, "taus": taus}


def load_npz_split(path: Path, split: str, prefix: bool) -> tuple[Array, Array, Array]:
    stem = f"{split}_" if prefix else ""
    with np.load(path, allow_pickle=False) as data:
        ids = data[f"{stem}sample_ids"]
        return ids, data[f"{stem}labels"], checked_logits(data[f"{stem}logits"], len(ids))


def load_aligned(path: Path, split: str, prefix: bool, lock: dict[str, Any]) -> Array:
    """Logits of one split in locked order (`aligned`), for archives with or without labels.

    Board score archives (Gate S4) carry no labels by design; their labels come from the lockfile
    by sample ID, so only the ID coverage is checked for them. Archives with labels are checked
    exactly as `aligned` does.
    """
    stem = f"{split}_" if prefix else ""
    with np.load(path, allow_pickle=False) as data:
        ids = data[f"{stem}sample_ids"]
        label_key = f"{stem}labels"
        labels = data[label_key] if label_key in data.files else None
        order = _alignment_order(ids, labels, lock, split)
        logits = checked_logits(data[f"{stem}logits"], len(order))
    return logits[order]


def softmax_probs(logits: npt.NDArray[np.float64], temperature: float) -> npt.NDArray[np.float64]:
    result: npt.NDArray[np.float64] = softmax(logits, temperature)
    return result


def common_header(lock_path: Path, gate: str) -> dict[str, Any]:
    """Provenance and scoring-contract fields every scored artifact carries."""
    return {
        "gate": gate,
        "dataset_lock": portable(str(lock_path)),
        "dataset_lock_sha256": sha256_file(lock_path),
        "git_commit": git_commit(Path(".")),
        "scoring_command": command_line(),
        "hazard_classes": [taxonomy.CLASSES[i] for i in taxonomy.HAZARD],
        "classes": list(taxonomy.CLASSES),
        "byte_model": {
            "discard_bytes": downlink.DISCARD_BYTES,
            "alert_bytes": downlink.ALERT_BYTES,
            "raw_tile_bytes": taxonomy.RAW_TILE_BYTES,
        },
        "missed_hazard_caps": list(CAPS),
        "bootstrap": {
            "resamples": RESAMPLES,
            "seed": SEED,
            "level": 0.95,
            "kinds": "tile-level (ci95) and event-cluster (ci95_event_cluster, whole events)",
        },
    }
