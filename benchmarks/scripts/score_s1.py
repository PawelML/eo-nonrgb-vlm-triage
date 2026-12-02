"""Gate S1 metrics: the adapted (LoRA-merged) BF16 VLM beside the frozen S0 rows, scored by the
same evaluator (`eo_triage.eval.scoring`, Rule 5).

The S0 rows are re-read from the S0 build folder and checked against the logit hashes recorded in
`artifacts/s0/`, so S1 compares against exactly the logits S0 published. Paired deltas (adapted
minus each S0 row) on `val_eval` with tile-level and event-cluster bootstrap 95% CIs.

    uv run python benchmarks/scripts/score_s1.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.eval import scoring
from eo_triage.eval.bootstrap import paired_bootstrap_delta
from eo_triage.provenance import sha256_file

S0_BUILD = Path("/data/eo-nonrgb-vlm-triage/build/s0")
S1_BUILD = Path("/data/eo-nonrgb-vlm-triage/build/s1")
FIELDS = ("macro_f1", "hazard_recall", "ece_uniform", "brier", "nll")


def vlm_logits(
    folder: Path, lock: dict[str, Any], recorded: dict[str, Any]
) -> dict[str, npt.NDArray[np.float64]]:
    out = {}
    for split in ("cal_fit", "val_eval"):
        path = folder / f"{split}_logits.npz"
        if sha256_file(path) != recorded[split]["logits_sha256"]:
            raise ValueError(f"{path} differs from the logits recorded for it")
        out[split] = scoring.aligned(
            *scoring.load_npz_split(path, split, prefix=False), lock, split
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=scoring.LOCK)
    parser.add_argument("--s0-build", type=Path, default=S0_BUILD)
    parser.add_argument("--s1-build", type=Path, default=S1_BUILD)
    parser.add_argument("--s0-artifacts", type=Path, default=Path("artifacts/s0"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/s1"))
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    common = scoring.common_header(args.lock, gate="S1")

    # Adapted row.
    meta = json.loads((args.s1_build / "vlm" / "run_meta.json").read_text(encoding="utf-8"))
    if meta["lock_sha256"] != common["dataset_lock_sha256"]:
        raise ValueError("the adapted run used another lockfile")
    adapted = vlm_logits(args.s1_build / "vlm", lock, meta["splits"])
    adapted_row, adapted_int = scoring.score_row(
        "adapted", (adapted["cal_fit"], 1.0), (adapted["val_eval"], 1.0), lock
    )
    artifact = {
        **common,
        "row": meta["row"],
        "platform": meta["platform"],
        "status": "measured",
        "model": meta["model"],
        "prompt": meta["prompt"],
        "versions": meta["versions"],
        "run_git_commit": meta["git_commit"],
        "run_command": meta["command"],
        "logits": {s: meta["splits"][s] for s in ("cal_fit", "val_eval")},
        "timing_rule1": meta["timing"],
        "peak_vram_gib": meta["peak_vram_gib"],
        "temperature": "raw option logits, T = 1 (calibration is Gate S3)",
        "metrics": adapted_row,
    }
    (args.out / "adapted_bf16_eval.json").write_text(json.dumps(artifact, indent=1) + "\n")

    # Frozen S0 rows, checked against the hashes S0 published.
    s0_vlm = json.loads((args.s0_artifacts / "unadapted_bf16_eval.json").read_text())
    s0_base = json.loads((args.s0_artifacts / "non_vlm_baseline_eval.json").read_text())
    others: dict[str, npt.NDArray[np.float64]] = {}
    unadapted = vlm_logits(args.s0_build / "vlm", lock, s0_vlm["logits"])
    others["unadapted_vlm"] = scoring.softmax_probs(unadapted["val_eval"], 1.0)
    for name in ("cnn", "spectral"):
        path = args.s0_build / "baselines" / f"{name}_logits.npz"
        if sha256_file(path) != s0_base["rows"][name]["logits_sha256"]:
            raise ValueError(f"{path} differs from the S0 artifact")
        val = scoring.aligned(
            *scoring.load_npz_split(path, "val_eval", prefix=True), lock, "val_eval"
        )
        others[name] = scoring.softmax_probs(val, 1.0)

    _, val_labels = scoring.locked_labels(lock, "val_eval")
    events = scoring.locked_events(lock, "val_eval")
    deltas: dict[str, Any] = {}
    for name, probs in others.items():
        for kind, clusters in (("tile", None), ("event_cluster", events)):
            deltas[f"adapted_minus_{name}_{kind}"] = {
                field: list(
                    paired_bootstrap_delta(
                        scoring.statistic(adapted_int["probs"], val_labels, field),
                        scoring.statistic(probs, val_labels, field),
                        len(val_labels),
                        resamples=scoring.RESAMPLES,
                        seed=scoring.SEED,
                        clusters=clusters,
                    )
                )
                for field in FIELDS
            }
    (args.out / "comparison.json").write_text(
        json.dumps({**common, "paired_deltas_val_eval_ci95": deltas}, indent=1) + "\n"
    )
    v = adapted_row["val_eval"]
    print(
        f"adapted acc {v['accuracy']:.3f} F1 {v['macro_f1']:.3f} "
        f"hazard recall {v['hazard_recall_any_class']:.3f} ECE {v['ece_uniform']:.3f}"
    )
    for key, d in deltas.items():
        print(key, {f: [round(x, 3) for x in d[f]] for f in ("macro_f1", "hazard_recall")})


if __name__ == "__main__":
    main()
