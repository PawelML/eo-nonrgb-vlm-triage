"""Gate S3 phase 3: the single `val_eval` scoring pass with the frozen calibration and thresholds.

Refuses to run unless `artifacts/s3/frozen_fit.json` and `frozen_two_threshold.json` are committed
and unmodified, and every row's logit files hash to what the frozen records saw. Nothing is fitted
here. For every row and variant (raw, recalibrated): metrics with tile-level and event-cluster
bootstrap CIs, the primary S0 policy at each frozen tau, the secondary two-threshold policy at its
frozen pair, paired deltas against recalibrated `adapted_bf16`, and the pre-registered checks
(ECE recovery, caps held, 60% target). Probabilities go to /data for the plots, so the figures
do not re-read `val_eval` logits.

    uv run python benchmarks/scripts/score_s3.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.data import taxonomy
from eo_triage.eval import calibration, downlink, scoring, two_threshold
from eo_triage.eval.bootstrap import bootstrap_ci, paired_bootstrap_delta
from eo_triage.provenance import portable, sha256_file

FROZEN = Path("artifacts/s3/frozen_fit.json")
FROZEN_TWO = Path("artifacts/s3/frozen_two_threshold.json")
OUT = Path("artifacts/s3/s3_eval.json")
PROBS_OUT = Path("/data/eo-nonrgb-vlm-triage/build/s3/val_eval_probs.npz")
REFERENCE = ("adapted_bf16", "recalibrated")
QUANTIZED = ("vllm_w4a16", "l4_vllm_fp8")
HEADLINE = ("adapted_bf16", "vllm_w4a16")
FIELDS = ("accuracy", "macro_f1", "ece_uniform", "brier", "nll", "hazard_recall")
POINT_FIELDS = ("downlink_saved", "missed_hazard_rate", "false_alert_rate")
PAIRED = ("macro_f1", "hazard_recall", "ece_uniform", "brier", "nll")

Array = npt.NDArray[np.float64]
Stat = Callable[[npt.NDArray[np.int64]], float]


def require_committed(paths: tuple[Path, ...]) -> None:
    for path in paths:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], check=False)
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], check=False)
        if tracked.returncode != 0 or clean.returncode != 0:
            raise SystemExit(f"{path} must be committed and unmodified before val_eval is scored")


def load_split(files: dict[str, Any], split: str, lock: dict[str, Any]) -> Array:
    """Logits of one split from the files the frozen fit recorded, after re-checking their hash."""
    if "cal_fit_and_val_eval" in files:
        record = files["cal_fit_and_val_eval"]
        prefix = True
    else:
        record = files[split]
        prefix = False
    path = Path(record["path"])
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"{path} changed since the frozen fit")
    return scoring.load_aligned(path, split, prefix, lock)


def ci_pair(stat: Stat, n: int, events: list[str]) -> dict[str, list[float]]:
    tile = bootstrap_ci(stat, n, resamples=scoring.RESAMPLES, seed=scoring.SEED)
    event = bootstrap_ci(stat, n, resamples=scoring.RESAMPLES, seed=scoring.SEED, clusters=events)
    return {"ci95": list(tile), "ci95_event_cluster": list(event)}


def two_stat(
    probs: Array, labels: npt.NDArray[np.int64], pair: tuple[float, float], name: str
) -> Stat:
    def stat(idx: npt.NDArray[np.int64]) -> float:
        point = two_threshold.two_threshold_point(
            probs[idx], labels[idx], scoring.raw_bytes(len(idx)), taxonomy.HAZARD, *pair
        )
        return float(getattr(point, name))

    return stat


def score_variant(
    name: str,
    variant: str,
    probs: Array,
    labels: npt.NDArray[np.int64],
    events: list[str],
    frozen_row: dict[str, Any],
    two_row: dict[str, Any],
    pre: dict[str, Any],
) -> dict[str, Any]:
    n = len(labels)
    log_probs = np.log(np.maximum(probs, 1e-300))
    metrics = scoring.split_metrics(probs, labels, (log_probs, 1.0))
    metrics.pop("_curve")
    cis = {f: ci_pair(scoring.statistic(probs, labels, f), n, events) for f in FIELDS}

    primary: dict[str, Any] = {}
    for key, fit in frozen_row["thresholds"][variant].items():
        tau = fit["tau"]
        entry: dict[str, Any] = {"cap": fit["cap"], "rule": fit["rule"], "tau": tau}
        if tau is not None:
            point = downlink.operating_point(
                probs, labels, scoring.raw_bytes(n), taxonomy.HAZARD, tau
            )
            entry["val_eval"] = scoring.point_dict(point)
            entry["cap_held"] = point.missed_hazard_rate <= fit["cap"] + 1e-12
            if fit["rule"] == pre["primary_rule"]:
                entry["val_eval_cis"] = {
                    f: ci_pair(scoring.statistic(probs, labels, f, tau), n, events)
                    for f in POINT_FIELDS
                }
        primary[key] = entry

    secondary: dict[str, Any] = {}
    for cap in pre["caps"]:
        fit = two_row["fits"][f"{variant}/{cap}"]
        entry = {"cap": cap, "tau_discard": fit["tau_discard"], "tau_alert": fit["tau_alert"]}
        if fit["tau_discard"] is not None and fit["tau_alert"] is not None:
            pair = (float(fit["tau_discard"]), float(fit["tau_alert"]))
            point = two_threshold.two_threshold_point(
                probs, labels, scoring.raw_bytes(n), taxonomy.HAZARD, *pair
            )
            entry["val_eval"] = scoring.point_dict(point)
            entry["cap_held"] = point.missed_hazard_rate <= cap + 1e-12
            entry["val_eval_cis"] = {
                f: ci_pair(two_stat(probs, labels, pair, f), n, events) for f in POINT_FIELDS
            }
        secondary[str(cap)] = entry
    return {
        "metrics": metrics,
        "cis": cis,
        "primary_policy": primary,
        "two_threshold_policy": secondary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=scoring.LOCK)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--probs-out", type=Path, default=PROBS_OUT)
    # Gate S4 reuses this pass unchanged for its board row; the defaults are the S3 run.
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--frozen-two", type=Path, default=FROZEN_TWO)
    parser.add_argument("--gate", default="S3")
    parser.add_argument(
        "--variant",
        choices=calibration.VARIANTS,
        default=REFERENCE[1],
        help="variant of the reference, the ECE check and the downlink checks",
    )
    parser.add_argument("--quantized", nargs="+", default=list(QUANTIZED))
    parser.add_argument("--headline", nargs="+", default=list(HEADLINE))
    parser.add_argument(
        "--f1-drop-rows", nargs="*", default=[], help="Macro-F1 drop check vs the reference"
    )
    parser.add_argument("--f1-drop-max", type=float, default=0.015)
    args = parser.parse_args()
    frozen_path, two_path = args.frozen, args.frozen_two
    require_committed((frozen_path, two_path))
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    header = scoring.common_header(args.lock, gate=args.gate)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    two = json.loads(two_path.read_text(encoding="utf-8"))
    reference_key = (REFERENCE[0], args.variant)
    if two["frozen_fit"]["sha256"] != sha256_file(frozen_path):
        raise ValueError("the two-threshold record was fitted from another frozen_fit.json")
    for record in (frozen, two):
        if record["dataset_lock_sha256"] != header["dataset_lock_sha256"]:
            raise ValueError("a frozen record was fitted on another lockfile")
    pre = frozen["pre_registration"]
    _, labels = scoring.locked_labels(lock, "val_eval")
    events = scoring.locked_events(lock, "val_eval")
    n = len(labels)

    results: dict[str, Any] = {}
    probs_of: dict[tuple[str, str], Array] = {}
    for name, frozen_row in frozen["rows"].items():
        logits = load_split(frozen_row["source"]["files"], "val_eval", lock)
        results[name] = {"platform": frozen_row["platform"], "variants": {}}
        for variant in calibration.VARIANTS:
            probs = calibration.frozen_probs(frozen_row["recalibration"], logits, variant)
            probs_of[(name, variant)] = probs
            results[name]["variants"][variant] = score_variant(
                name, variant, probs, labels, events, frozen_row, two["rows"][name], pre
            )
        print(f"scored {name}")

    reference = probs_of[reference_key]
    for (name, variant), probs in probs_of.items():
        if (name, variant) == reference_key:
            continue
        results[name]["variants"][variant][f"paired_vs_adapted_bf16_{args.variant}"] = {
            field: {
                kind: list(
                    paired_bootstrap_delta(
                        scoring.statistic(probs, labels, field),
                        scoring.statistic(reference, labels, field),
                        n,
                        resamples=scoring.RESAMPLES,
                        seed=scoring.SEED,
                        clusters=clusters,
                    )
                )
                for kind, clusters in (("tile", None), ("event_cluster", events))
            }
            for field in PAIRED
        }

    primary_key = f"{pre['primary_cap']}/{pre['primary_rule']}"
    var = args.variant
    ref_metrics = results[REFERENCE[0]]["variants"][var]["metrics"]
    ref_ece = ref_metrics["ece_uniform"]
    checks: dict[str, Any] = {
        "variant": var,
        "ece_recovery": {
            row: {
                "ece_uniform": results[row]["variants"][var]["metrics"]["ece_uniform"],
                "reference_ece_uniform": ref_ece,
                "margin": pre["ece_recovery_margin"],
                "met": results[row]["variants"][var]["metrics"]["ece_uniform"]
                <= ref_ece + pre["ece_recovery_margin"],
            }
            for row in args.quantized
        },
        "downlink_target_primary_policy": {},
        "downlink_target_two_threshold_policy": {},
    }
    if args.f1_drop_rows:
        checks["macro_f1_drop"] = {
            row: {
                "macro_f1": results[row]["variants"][var]["metrics"]["macro_f1"],
                "reference_macro_f1": ref_metrics["macro_f1"],
                "drop": ref_metrics["macro_f1"]
                - results[row]["variants"][var]["metrics"]["macro_f1"],
                "max_drop": args.f1_drop_max,
                "met": ref_metrics["macro_f1"]
                - results[row]["variants"][var]["metrics"]["macro_f1"]
                < args.f1_drop_max,
            }
            for row in args.f1_drop_rows
        }
    for row, result in results.items():
        point = result["variants"][var]["primary_policy"][primary_key]
        saved = (point.get("val_eval") or {}).get("downlink_saved")
        checks["downlink_target_primary_policy"][row] = {
            "downlink_saved": saved,
            "cap_held": point.get("cap_held"),
            "met": bool(
                saved is not None and saved >= pre["downlink_target"] and point["cap_held"]
            ),
        }
        second = result["variants"][var]["two_threshold_policy"][str(pre["primary_cap"])]
        saved2 = (second.get("val_eval") or {}).get("downlink_saved")
        checks["downlink_target_two_threshold_policy"][row] = {
            "downlink_saved": saved2,
            "cap_held": second.get("cap_held"),
            "false_alert_rate": (second.get("val_eval") or {}).get("false_alert_rate"),
            "met": bool(
                saved2 is not None and saved2 >= pre["downlink_target"] and second["cap_held"]
            ),
        }

    args.probs_out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {"labels": labels, "events": np.asarray(events)}
    arrays.update({f"{row}__{variant}": p for (row, variant), p in probs_of.items()})
    np.savez(args.probs_out, **arrays)
    artifact = {
        **header,
        "work_item": "S3 phase 3: single val_eval pass with frozen calibration and thresholds",
        "frozen_fit": {"path": str(frozen_path), "sha256": sha256_file(frozen_path)},
        "frozen_two_threshold": {"path": str(two_path), "sha256": sha256_file(two_path)},
        "pre_registration": pre,
        "two_threshold_pre_registration": two["pre_registration"],
        "val_eval_probs": {
            "path": portable(str(args.probs_out)),
            "sha256": sha256_file(args.probs_out),
        },
        "headline_rows": list(args.headline),
        "checks": checks,
        "rows": results,
    }
    args.out.write_text(json.dumps(artifact, indent=1) + "\n", encoding="utf-8")
    for row in results:
        rec = results[row]["variants"][var]
        p1 = rec["primary_policy"][primary_key].get("val_eval") or {}
        p2 = rec["two_threshold_policy"][str(pre["primary_cap"])].get("val_eval") or {}
        print(
            f"{row}: F1 {rec['metrics']['macro_f1']:.3f} ECE {rec['metrics']['ece_uniform']:.3f} | "
            f"S0 policy saved {p1.get('downlink_saved', float('nan')):.3f} "
            f"missed {p1.get('missed_hazard_rate', float('nan')):.3f} | two-threshold saved "
            f"{p2.get('downlink_saved', float('nan')):.3f} missed "
            f"{p2.get('missed_hazard_rate', float('nan')):.3f} FA "
            f"{p2.get('false_alert_rate', float('nan')):.3f}"
        )


if __name__ == "__main__":
    main()
