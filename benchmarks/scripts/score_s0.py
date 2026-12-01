"""Gate S0 metrics from saved logits: one evaluator for every row (Rule 5, like-for-like).

Rows: the unadapted BF16 VLM (raw logits, and with the checkpoint's stock temperature), the CNN
baseline and the spectral logistic baseline. For each row and each of `cal_fit` / `val_eval`:
classification and calibration metrics, the downlink Pareto sweep over tau, and two kinds of
operating point at the pre-registered missed-hazard caps:

- `cal_fit_tau`: tau is chosen on `cal_fit` (largest saving with missed-hazard <= cap) and then
  applied unchanged to `val_eval`. This is the honest deployable number.
- `val_eval_oracle`: the best point on the `val_eval` curve itself. Descriptive only (it is chosen
  on the test split), reported so the curve's shape is visible.

`val_eval` numbers carry 1,000-resample bootstrap 95% CIs (seed 0); row-vs-row deltas use the same
resamples (paired). Nothing here fits anything on `val_eval`.

    uv run python benchmarks/scripts/score_s0.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.data import taxonomy
from eo_triage.eval import downlink
from eo_triage.eval.bootstrap import bootstrap_ci, paired_bootstrap_delta
from eo_triage.eval.metrics import classification_report, ece, softmax
from eo_triage.provenance import command_line, git_commit, portable, sha256_file

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
BUILD = Path("/data/eo-nonrgb-vlm-triage/build/s0")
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


def aligned(
    ids: Array, labels: Array, logits: Array, lock: dict[str, Any], split: str
) -> npt.NDArray[np.float64]:
    """Logits in locked sample order, after checking the IDs and labels against the lockfile."""
    want_ids, want_labels = locked_labels(lock, split)
    index = {str(sample_id): i for i, sample_id in enumerate(ids)}
    if set(index) != set(want_ids) or len(index) != len(ids):
        raise ValueError(f"{split}: logits do not cover exactly the locked samples")
    order = np.asarray([index[s] for s in want_ids])
    if not np.array_equal(np.asarray(labels, dtype=np.int64)[order], want_labels):
        raise ValueError(f"{split}: labels differ from the lockfile")
    result: npt.NDArray[np.float64] = np.asarray(logits, dtype=np.float64)[order]
    return result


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
    data = np.load(path, allow_pickle=False)
    if prefix:
        return data[f"{split}_sample_ids"], data[f"{split}_labels"], data[f"{split}_logits"]
    return data["sample_ids"], data["labels"], data["logits"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--build", type=Path, default=BUILD)
    parser.add_argument("--out", type=Path, default=Path("artifacts/s0"))
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    common = {
        "gate": "S0",
        "dataset_lock": portable(str(args.lock)),
        "dataset_lock_sha256": sha256_file(args.lock),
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

    # Unadapted VLM: raw option logits (T = 1) and the checkpoint's stock temperature.
    vlm_dir = args.build / "vlm"
    vlm_meta = json.loads((vlm_dir / "run_meta.json").read_text(encoding="utf-8"))
    if vlm_meta["lock_sha256"] != common["dataset_lock_sha256"]:
        raise ValueError("the VLM run used another lockfile")
    vlm: dict[str, npt.NDArray[np.float64]] = {}
    for split in ("cal_fit", "val_eval"):
        path = vlm_dir / f"{split}_logits.npz"
        if sha256_file(path) != vlm_meta["splits"][split]["logits_sha256"]:
            raise ValueError(f"{path} differs from the logits the run recorded")
        vlm[split] = aligned(*load_npz_split(path, split, prefix=False), lock, split)
    stock_t = float(vlm_meta["splits"]["val_eval"]["stock_temperature"])
    vlm_raw, vlm_raw_int = score_row("vlm_raw", (vlm["cal_fit"], 1.0), (vlm["val_eval"], 1.0), lock)
    vlm_stock, _ = score_row(
        "vlm_stock", (vlm["cal_fit"], stock_t), (vlm["val_eval"], stock_t), lock
    )
    vlm_artifact = {
        **common,
        "row": "unadapted_bf16_zero_shot",
        "platform": vlm_meta["platform"],
        "status": "measured",
        "model": vlm_meta["model"],
        "prompt": vlm_meta["prompt"],
        "versions": vlm_meta["versions"],
        "run_git_commit": vlm_meta["git_commit"],
        "run_command": vlm_meta["command"],
        "logits": {s: vlm_meta["splits"][s] for s in ("cal_fit", "val_eval")},
        "timing_rule1": vlm_meta["timing"],
        "peak_vram_gib": vlm_meta["peak_vram_gib"],
        "variants": {"raw_logits_T1": vlm_raw, "stock_temperature": vlm_stock},
    }
    (args.out / "unadapted_bf16_eval.json").write_text(json.dumps(vlm_artifact, indent=1) + "\n")

    # Non-VLM baselines trained on train_adapt only.
    base_dir = args.build / "baselines"
    train_log = json.loads((base_dir / "train_log.json").read_text(encoding="utf-8"))
    rows: dict[str, Any] = {}
    internals: dict[str, Any] = {}
    for name in ("cnn", "spectral"):
        path = base_dir / f"{name}_logits.npz"
        logits = {
            split: aligned(*load_npz_split(path, split, prefix=True), lock, split)
            for split in ("cal_fit", "val_eval")
        }
        rows[name], internals[name] = score_row(
            name, (logits["cal_fit"], 1.0), (logits["val_eval"], 1.0), lock
        )
        rows[name]["logits_sha256"] = sha256_file(path)
    base_artifact = {
        **common,
        "row": "non_vlm_baselines",
        "pinned_baseline": "cnn",
        "platform": "rtx3090_server",
        "status": "measured",
        "train_log": train_log,
        "rows": rows,
    }
    (args.out / "non_vlm_baseline_eval.json").write_text(json.dumps(base_artifact, indent=1) + "\n")

    # Paired comparisons on val_eval (same bootstrap resamples for both rows).
    _, val_labels = locked_labels(lock, "val_eval")
    comparisons: dict[str, Any] = {}
    for other in ("cnn", "spectral"):
        pair: dict[str, Any] = {}
        for field in ("macro_f1", "ece_uniform", "brier", "nll"):
            pair[field] = list(
                paired_bootstrap_delta(
                    statistic(vlm_raw_int["probs"], val_labels, field),
                    statistic(internals[other]["probs"], val_labels, field),
                    len(val_labels),
                    resamples=RESAMPLES,
                    seed=SEED,
                )
            )
        comparisons[f"vlm_raw_minus_{other}"] = pair
        comparisons[f"vlm_raw_minus_{other}_event_cluster"] = {
            field: list(
                paired_bootstrap_delta(
                    statistic(vlm_raw_int["probs"], val_labels, field),
                    statistic(internals[other]["probs"], val_labels, field),
                    len(val_labels),
                    resamples=RESAMPLES,
                    seed=SEED,
                    clusters=locked_events(lock, "val_eval"),
                )
            )
            for field in ("macro_f1", "ece_uniform", "brier", "nll")
        }
    (args.out / "comparison.json").write_text(
        json.dumps({**common, "paired_deltas_val_eval_ci95": comparisons}, indent=1) + "\n"
    )
    for label, section in (("vlm_raw", vlm_raw), ("vlm_stock", vlm_stock), *rows.items()):
        v = section["val_eval"]
        op = section["cal_fit_tau_operating_points"].get("0.05")
        saved = None if op is None else round(op["val_eval"]["downlink_saved"], 4)
        missed = None if op is None else round(op["val_eval"]["missed_hazard_rate"], 4)
        print(
            f"{label:10s} acc {v['accuracy']:.3f} F1 {v['macro_f1']:.3f} "
            f"ECE {v['ece_uniform']:.3f} saved@5% {saved} missed {missed}"
        )


if __name__ == "__main__":
    main()
