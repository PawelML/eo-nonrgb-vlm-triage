"""Gate S3 phases 1-2: recalibration and escalation thresholds fitted on `cal_fit` only, frozen.

For every row of `docs/specs/s3-calibration.md`: the raw variant (T = 1) and the recalibrated
variant (temperature, or vector scaling when the pre-registered bias + grouped cross-validation
test asks for it), then tau for each cap and threshold rule. Writes
`artifacts/s3/frozen_fit.json`, which must be committed before `val_eval` is scored.

`val_eval` is never opened: per-split logit files are hashed (bytes only) so the later scoring pass
can prove it reads the logits that existed at freeze time; combined baseline archives are read only
through their `cal_fit_*` keys.

    uv run python benchmarks/scripts/fit_s3.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.data import taxonomy
from eo_triage.eval import calibration, scoring, two_threshold
from eo_triage.eval.metrics import nll, softmax
from eo_triage.provenance import sha256_file

BUILD = Path("/data/eo-nonrgb-vlm-triage/build")
OUT = Path("artifacts/s3/frozen_fit.json")
OUT_TWO_THRESHOLD = Path("artifacts/s3/frozen_two_threshold.json")
FALSE_ALERT_CAP = 0.10
CAPS = (0.05, 0.02, 0.01)
PRIMARY_CAP = 0.05
PRIMARY_RULE = "clopper_pearson"
CONFIDENCE = 0.95
BIAS_TRIGGER = 0.02
VECTOR_L2 = 1e-2
FOLDS = 5
FOLD_SEED = 0

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Row:
    name: str
    platform: str
    folder: Path | None = None  # per-split VLM logits with run_meta.json
    archive: Path | None = None  # combined S0 baseline archive
    archive_key: str = ""


ROWS: tuple[Row, ...] = (
    Row("unadapted_bf16", "rtx3090_server", folder=BUILD / "s0" / "vlm"),
    Row("cnn", "rtx3090_server", archive=BUILD / "s0" / "baselines" / "cnn_logits.npz"),
    Row("spectral", "rtx3090_server", archive=BUILD / "s0" / "baselines" / "spectral_logits.npz"),
    Row("adapted_bf16", "rtx3090_server", folder=BUILD / "s1" / "vlm"),
    Row("vllm_bf16", "rtx3090_server", folder=BUILD / "s2" / "vllm_bf16"),
    Row("vllm_w4a16", "rtx3090_server", folder=BUILD / "s2" / "vllm_w4a16"),
    Row("l4_eager_bf16", "colab_l4_sm89", folder=BUILD / "s2" / "l4" / "l4_eager_bf16"),
    Row("l4_vllm_bf16", "colab_l4_sm89", folder=BUILD / "s2" / "l4" / "l4_vllm_bf16"),
    Row("l4_vllm_fp8", "colab_l4_sm89", folder=BUILD / "s2" / "l4" / "l4_vllm_fp8"),
)
# Gate S4: the board row, fitted with this unchanged procedure (`--rows`, `--out`, `--gate`).
EXTRA_ROWS: tuple[Row, ...] = (
    Row("jetson_w4a16", "jetson_edge_verified", folder=BUILD / "s4" / "jetson_w4a16"),
)
BASELINE_ARTIFACT = Path("artifacts/s0/non_vlm_baseline_eval.json")


def load_cal_fit(row: Row, lock: dict[str, Any], lock_sha: str) -> tuple[Array, dict[str, Any]]:
    """`cal_fit` logits in locked order, plus the file record (val_eval hashed, never parsed)."""
    if row.folder is not None:
        meta = json.loads((row.folder / "run_meta.json").read_text(encoding="utf-8"))
        if meta["lock_sha256"] != lock_sha:
            raise ValueError(f"{row.name}: logits were produced for another lockfile")
        if meta["platform"] != row.platform:
            raise ValueError(f"{row.name}: run_meta platform {meta['platform']!r}")
        files: dict[str, Any] = {}
        for split in ("cal_fit", "val_eval"):
            path = row.folder / f"{split}_logits.npz"
            digest = sha256_file(path)
            if digest != meta["splits"][split]["logits_sha256"]:
                raise ValueError(f"{path} differs from the logits its run recorded")
            files[split] = {"path": str(path), "sha256": digest}
        logits = scoring.load_aligned(row.folder / "cal_fit_logits.npz", "cal_fit", False, lock)
        source = {"run_meta_row": meta["row"], "run_git_commit": meta["git_commit"]}
    else:
        assert row.archive is not None
        digest = sha256_file(row.archive)
        recorded = json.loads(BASELINE_ARTIFACT.read_text(encoding="utf-8"))
        name = row.archive.name.removesuffix("_logits.npz")
        if recorded["rows"][name]["logits_sha256"] != digest:
            raise ValueError(f"{row.archive} differs from {BASELINE_ARTIFACT}")
        files = {"cal_fit_and_val_eval": {"path": str(row.archive), "sha256": digest}}
        with np.load(row.archive, allow_pickle=False) as data:  # lazy: only cal_fit_* keys load
            ids, labels, logits = (data[f"cal_fit_{k}"] for k in ("sample_ids", "labels", "logits"))
        source = {"scored_in": str(BASELINE_ARTIFACT)}
        logits = scoring.aligned(ids, labels, logits, lock, "cal_fit")
    return logits, {**source, "files": files}


def event_folds(events: list[str]) -> npt.NDArray[np.int64]:
    unique = sorted(set(events))
    order = np.random.default_rng(FOLD_SEED).permutation(len(unique))
    fold_of = {unique[i]: int(rank % FOLDS) for rank, i in enumerate(order)}
    return np.asarray([fold_of[e] for e in events], dtype=np.int64)


def grouped_cv_nll(
    logits: Array, labels: npt.NDArray[np.int64], folds: npt.NDArray[np.int64]
) -> dict[str, float]:
    """Held-out NLL of temperature and vector scaling, folds = whole flood events."""
    held: dict[str, list[float]] = {"temperature": [], "vector": []}
    for fold in range(FOLDS):
        fit, test = folds != fold, folds == fold
        t = calibration.fit_temperature(logits[fit], labels[fit])
        held["temperature"].append(nll(softmax(logits[test], t), labels[test]) * int(test.sum()))
        vec = calibration.fit_vector_scaling(logits[fit], labels[fit], l2=VECTOR_L2)
        held["vector"].append(nll(softmax(vec.apply(logits[test])), labels[test]) * int(test.sum()))
    return {k: float(sum(v) / len(labels)) for k, v in held.items()}


def thresholds(probs: Array, labels: npt.NDArray[np.int64]) -> dict[str, Any]:
    raw = scoring.raw_bytes(len(labels))
    out: dict[str, Any] = {}
    for cap in CAPS:
        for rule in calibration.THRESHOLD_RULES:
            chosen = calibration.select_threshold(
                probs, labels, raw, taxonomy.HAZARD, cap, rule, confidence=CONFIDENCE
            )
            out[f"{cap}/{rule}"] = {
                "cap": cap,
                "rule": rule,
                "tau": chosen.tau,
                "missed_count": chosen.missed_count,
                "hazard_count": chosen.hazard_count,
                "bound": chosen.bound,
                "cal_fit": scoring.point_dict(chosen.point),
            }
    return out


def fit_row(
    row: Row, logits: Array, labels: npt.NDArray[np.int64], folds: npt.NDArray[np.int64]
) -> dict[str, Any]:
    temperature = calibration.fit_temperature(logits, labels)
    t_probs = softmax(logits, temperature)
    bias = calibration.class_bias(t_probs, labels)
    biased = bool(np.max(np.abs(bias)) > BIAS_TRIGGER)
    cv = grouped_cv_nll(logits, labels, folds) if biased else None
    use_vector = bool(biased and cv is not None and cv["vector"] < cv["temperature"])
    recal: dict[str, Any] = {
        "temperature": temperature,
        "class_bias_after_temperature": [float(b) for b in bias],
        "bias_trigger_exceeded": biased,
        "grouped_cv_nll": cv,
        "method": "vector_scaling" if use_vector else "temperature",
    }
    if use_vector:
        vec = calibration.fit_vector_scaling(logits, labels, l2=VECTOR_L2)
        recal["vector_scaling"] = {"scale": list(vec.scale), "bias": list(vec.bias)}
        r_probs = softmax(vec.apply(logits))
    else:
        r_probs = t_probs
    raw_probs = softmax(logits, 1.0)
    recal["cal_fit_nll"] = {"raw": nll(raw_probs, labels), "recalibrated": nll(r_probs, labels)}
    return {
        "recalibration": recal,
        "thresholds": {
            "raw": thresholds(raw_probs, labels),
            "recalibrated": thresholds(r_probs, labels),
        },
    }


def fit_two_thresholds(args: argparse.Namespace) -> None:
    """Secondary policy (owner decision at approval): discard on P(clear), alert on P(flood)."""
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    header = scoring.common_header(args.lock, gate=args.gate)
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    if frozen["dataset_lock_sha256"] != header["dataset_lock_sha256"]:
        raise ValueError(f"{args.frozen} was fitted on another lockfile")
    _, labels = scoring.locked_labels(lock, "cal_fit")
    raw = scoring.raw_bytes(len(labels))
    rows: dict[str, Any] = {}
    for row in args.selected:
        logits, source = load_cal_fit(row, lock, header["dataset_lock_sha256"])
        if source["files"] != frozen["rows"][row.name]["source"]["files"]:
            raise ValueError(f"{row.name}: logit files differ from the frozen fit")
        recal = frozen["rows"][row.name]["recalibration"]
        fits: dict[str, Any] = {}
        for variant in calibration.VARIANTS:
            probs = calibration.frozen_probs(recal, logits, variant)
            for cap in CAPS:
                chosen = two_threshold.select_two_thresholds(
                    probs, labels, raw, taxonomy.HAZARD, cap, FALSE_ALERT_CAP, confidence=CONFIDENCE
                )
                fits[f"{variant}/{cap}"] = {
                    **{k: v for k, v in vars(chosen).items() if k != "point"},
                    "cal_fit": scoring.point_dict(chosen.point),
                }
        rows[row.name] = {"platform": row.platform, "fits": fits}
        primary = fits[f"recalibrated/{PRIMARY_CAP}"]
        print(
            f"{row.name}: tau_d {primary['tau_discard']} tau_a {primary['tau_alert']} "
            f"cal_fit {primary['cal_fit']}"
        )
    record = {
        **header,
        "work_item": "S3 secondary two-threshold policy on cal_fit, frozen before val_eval",
        "splits_read": ["cal_fit"],
        "val_eval_opened": False,
        "spec": "docs/specs/s3-calibration.md",
        "frozen_fit": {"path": str(args.frozen), "sha256": sha256_file(args.frozen)},
        "pre_registration": {
            "policy": "discard if P(clear) >= tau_d; else alert if P(flood) >= tau_a; else raw",
            "missed_caps": list(CAPS),
            "primary_missed_cap": PRIMARY_CAP,
            "false_alert_cap": FALSE_ALERT_CAP,
            "bound": "one-sided Clopper-Pearson",
            "confidence": CONFIDENCE,
            "tie_rule": "smallest admissible tau_d, then smallest admissible tau_a",
        },
        "rows": rows,
    }
    with args.out.open("w" if args.gate == "S3" else "x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=scoring.LOCK)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--two-threshold",
        action="store_true",
        help="fit the secondary two-threshold policy from the frozen calibration maps",
    )
    parser.add_argument("--frozen", type=Path, default=OUT)
    known = {row.name: row for row in ROWS + EXTRA_ROWS}
    parser.add_argument(
        "--rows", nargs="+", choices=list(known), default=[row.name for row in ROWS]
    )
    parser.add_argument("--gate", default="S3")
    args = parser.parse_args()
    if args.gate != "S3":
        if args.out is None or args.out.resolve() in {
            OUT.resolve(),
            OUT_TWO_THRESHOLD.resolve(),
        }:
            parser.error("--out must be explicit and differ from the S3 defaults")
        if args.out.exists() or args.out.is_symlink():
            parser.error(f"{args.out} exists; the frozen record is written once")
        args.out.parent.mkdir(parents=True, exist_ok=True)
    args.selected = [known[name] for name in args.rows]
    if args.two_threshold:
        args.out = args.out or OUT_TWO_THRESHOLD
        fit_two_thresholds(args)
        return
    args.out = args.out or OUT
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    header = scoring.common_header(args.lock, gate=args.gate)
    _, labels = scoring.locked_labels(lock, "cal_fit")
    folds = event_folds(scoring.locked_events(lock, "cal_fit"))

    rows: dict[str, Any] = {}
    for row in args.selected:
        logits, source = load_cal_fit(row, lock, header["dataset_lock_sha256"])
        # centred per tile: vLLM rows store log-probabilities (logits minus a per-tile constant);
        # the softmax ignores the constant, vector scaling does not, so every row is centred.
        logits = logits - logits.mean(axis=1, keepdims=True)
        rows[row.name] = {
            "platform": row.platform,
            "source": source,
            **fit_row(row, logits, labels, folds),
        }
        recal = rows[row.name]["recalibration"]
        primary = rows[row.name]["thresholds"]["recalibrated"][f"{PRIMARY_CAP}/{PRIMARY_RULE}"]
        print(
            f"{row.name}: T {recal['temperature']:.3f} method {recal['method']} "
            f"NLL {recal['cal_fit_nll']['raw']:.4f} -> {recal['cal_fit_nll']['recalibrated']:.4f}; "
            f"5% CP tau {primary['tau']} saved "
            f"{(primary['cal_fit'] or {}).get('downlink_saved', float('nan')):.3f}"
        )

    record = {
        **header,
        "work_item": "S3 phases 1-2: calibration and thresholds on cal_fit, frozen before val_eval",
        "splits_read": ["cal_fit"],
        "val_eval_opened": False,
        "spec": "docs/specs/s3-calibration.md",
        "pre_registration": {
            "caps": list(CAPS),
            "primary_cap": PRIMARY_CAP,
            "primary_rule": PRIMARY_RULE,
            "rules": list(calibration.THRESHOLD_RULES),
            "confidence": CONFIDENCE,
            "logits_centred_per_tile": True,
            "bias_trigger": BIAS_TRIGGER,
            "vector_l2": VECTOR_L2,
            "cv_folds": FOLDS,
            "cv_fold_seed": FOLD_SEED,
            "ece_recovery_margin": 0.015,
            "downlink_target": 0.60,
        },
        "cal_fit": {
            "tiles": len(labels),
            "hazard_tiles": int(np.isin(labels, taxonomy.HAZARD).sum()),
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w" if args.gate == "S3" else "x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
