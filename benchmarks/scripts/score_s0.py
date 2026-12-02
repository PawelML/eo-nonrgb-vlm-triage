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
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.eval.bootstrap import paired_bootstrap_delta
from eo_triage.eval.scoring import (
    LOCK,
    RESAMPLES,
    SEED,
    aligned,
    common_header,
    load_npz_split,
    locked_events,
    locked_labels,
    score_row,
    statistic,
)
from eo_triage.provenance import sha256_file

BUILD = Path("/data/eo-nonrgb-vlm-triage/build/s0")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--build", type=Path, default=BUILD)
    parser.add_argument("--out", type=Path, default=Path("artifacts/s0"))
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    common = common_header(args.lock, gate="S0")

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
