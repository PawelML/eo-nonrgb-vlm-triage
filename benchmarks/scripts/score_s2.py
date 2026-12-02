"""Gate S2 metrics: every S2 row that exists, beside the S1 adapted eager BF16 reference, scored by
the shared evaluator (`eo_triage.eval.scoring`, Rule 5).

Nothing is fitted or chosen here: each row is scored on its raw option scores at temperature 1
(calibration is Gate S3). The vLLM rows store option log-probabilities rather than raw logits; they
differ by a per-tile constant that softmax and the centred parity remove, so they are treated
exactly like logits.

A row is `pending` while its build folder has no `run_meta.json`, and a reference to a pending row
is skipped. Every measured row is checked against the lockfile and the logit hashes in its run
metadata; the S1 reference is also checked against the hashes in
`artifacts/s1/adapted_bf16_eval.json`.
Parity to each reference is computed on both splits. Paired deltas against the S1 reference on
`val_eval` use tile-level and event-cluster bootstrap 95% CIs, as in `score_s1.py`.

    uv run python benchmarks/scripts/score_s2.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.eval import scoring
from eo_triage.eval.bootstrap import paired_bootstrap_delta
from eo_triage.eval.parity import logit_parity
from eo_triage.provenance import portable, sha256_file

SPLITS = ("cal_fit", "val_eval")
FIELDS = ("macro_f1", "hazard_recall", "ece_uniform", "brier", "nll")
REFERENCE = "adapted_bf16"
S1_ARTIFACT = Path("artifacts/s1/adapted_bf16_eval.json")
S2_BUILD = Path("/data/eo-nonrgb-vlm-triage/build/s2")
S1_VLM_BUILD = Path("/data/eo-nonrgb-vlm-triage/build/s1/vlm")
S2_ARTIFACTS = Path("artifacts/s2")

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Row:
    name: str
    build: Path
    timing: Path | None = None
    check: Path | None = None
    references: tuple[tuple[str, str], ...] = ()


ROWS: tuple[Row, ...] = (
    Row("adapted_bf16", S1_VLM_BUILD),
    Row(
        "vllm_bf16",
        S2_BUILD / "vllm_bf16",
        timing=S2_ARTIFACTS / "vllm_bf16_timing.json",
        check=S2_ARTIFACTS / "vllm_bf16_check.json",
        references=(("engine_drift", "adapted_bf16"),),
    ),
    Row(
        "vllm_w4a16",
        S2_BUILD / "vllm_w4a16",
        timing=S2_ARTIFACTS / "vllm_w4a16_timing.json",
        check=S2_ARTIFACTS / "vllm_w4a16_check.json",
        references=(("quantization_drift", "vllm_bf16"), ("total_drift", "adapted_bf16")),
    ),
    Row(
        "vllm_w4a16_fused",
        S2_BUILD / "vllm_w4a16_fused",
        timing=S2_ARTIFACTS / "vllm_w4a16_fused_timing.json",
        check=S2_ARTIFACTS / "vllm_w4a16_fused_check.json",
        references=(("prep_drift", "vllm_w4a16"), ("total_drift", "adapted_bf16")),
    ),
    Row(
        "l4_eager_bf16",
        S2_BUILD / "l4" / "l4_eager_bf16",
        references=(("platform_drift", "adapted_bf16"),),
    ),
    Row(
        "l4_vllm_bf16",
        S2_BUILD / "l4" / "l4_vllm_bf16",
        timing=S2_BUILD / "l4" / "artifacts" / "l4_vllm_bf16_timing.json",
        check=S2_BUILD / "l4" / "artifacts" / "l4_vllm_bf16_check.json",
        references=(
            ("l4_engine_drift", "l4_eager_bf16"),
            ("platform_and_engine_drift", "adapted_bf16"),
        ),
    ),
    Row(
        "l4_vllm_fp8",
        S2_BUILD / "l4" / "l4_vllm_fp8",
        timing=S2_BUILD / "l4" / "artifacts" / "l4_vllm_fp8_timing.json",
        check=S2_BUILD / "l4" / "artifacts" / "l4_vllm_fp8_check.json",
        references=(("quantization_drift", "l4_vllm_bf16"), ("total_drift", "adapted_bf16")),
    ),
)


@dataclass
class Measured:
    artifact: dict[str, Any]
    logits: dict[str, Array]
    val_probs: Array


def load_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def vlm_logits(folder: Path, lock: dict[str, Any], recorded: dict[str, Any]) -> dict[str, Array]:
    out: dict[str, Array] = {}
    for split in SPLITS:
        path = folder / f"{split}_logits.npz"
        if sha256_file(path) != recorded[split]["logits_sha256"]:
            raise ValueError(f"{path} differs from the logits recorded for it")
        out[split] = scoring.aligned(
            *scoring.load_npz_split(path, split, prefix=False), lock, split
        )
    return out


def sidecar(path: Path, lock_sha: str) -> dict[str, Any]:
    """A timing or check artifact, which must be for the same lockfile."""
    data = load_json(path)
    if data.get("lock_sha256") != lock_sha:
        raise ValueError(f"{path} was produced for another lockfile")
    return data


def measure(row: Row, lock: dict[str, Any], common: dict[str, Any]) -> Measured:
    meta = load_json(row.build / "run_meta.json")
    if meta["lock_sha256"] != common["dataset_lock_sha256"]:
        raise ValueError(f"{row.name}: the run used another lockfile")
    logits = vlm_logits(row.build, lock, meta["splits"])

    if row.name == REFERENCE:
        recorded = load_json(S1_ARTIFACT)["logits"]
        for split in SPLITS:
            if recorded[split]["logits_sha256"] != meta["splits"][split]["logits_sha256"]:
                raise ValueError(f"{split} logits differ from {S1_ARTIFACT}")

    metrics, internals = scoring.score_row(
        row.name, (logits["cal_fit"], 1.0), (logits["val_eval"], 1.0), lock
    )

    timing_record: dict[str, Any] | None = None
    if row.timing is None:
        timing: dict[str, Any] = meta["timing"]
        peak: float = meta["peak_vram_gib"]
    else:
        timing_art = sidecar(row.timing, common["dataset_lock_sha256"])
        timing = timing_art["timing"]
        peak = timing_art["peak_vram_gib"]
        timing_record = {"path": str(row.timing), "sha256": sha256_file(row.timing)}

    check_record: dict[str, Any] | None = None
    if row.check is not None:
        check_art = sidecar(row.check, common["dataset_lock_sha256"])
        digest = sha256_file(row.check)
        recorded_check = meta.get("check_record")
        if recorded_check is not None and recorded_check["sha256"] != digest:
            raise ValueError(f"{row.check} differs from the check recorded in {row.name} run_meta")
        check_record = {
            "path": str(row.check),
            "sha256": digest,
            "parity": check_art["parity"],
            "passed": check_art["passed"],
        }

    artifact: dict[str, Any] = {
        **common,
        "row": row.name,
        "run_meta_row": meta["row"],
        "platform": meta["platform"],
        "status": "measured",
        "checkpoint": meta.get("checkpoint", meta.get("model")),
        "versions": meta["versions"],
        "run_git_commit": meta["git_commit"],
        "run_command": meta["command"],
        "logits": {s: meta["splits"][s] for s in SPLITS},
        "timing_rule1": timing,
        "peak_vram_gib": peak,
        "timing_artifact": timing_record,
        "check_artifact": check_record,
        "temperature": "raw option scores, T = 1 (calibration is Gate S3)",
        "metrics": metrics,
        "parity": {},
    }
    val_probs: Array = internals["probs"]
    return Measured(artifact=artifact, logits=logits, val_probs=val_probs)


def parity_for(
    row: Row, current: Measured, measured: dict[str, Measured], status: dict[str, str]
) -> dict[str, Any]:
    """Parity of this row against each reference it names; pending references are skipped."""
    out: dict[str, Any] = {}
    for label, ref_name in row.references:
        if ref_name not in measured:
            if status.get(ref_name) == "pending":
                continue
            raise ValueError(f"{row.name}: reference {ref_name} is not scored before this row")
        ref = measured[ref_name]
        out[label] = {
            "reference": ref_name,
            **{split: logit_parity(ref.logits[split], current.logits[split]) for split in SPLITS},
        }
    return out


def summary_of(artifact: dict[str, Any]) -> dict[str, Any]:
    timing = artifact["timing_rule1"]
    val = artifact["metrics"]["val_eval"]
    return {
        "platform": artifact["platform"],
        "p50_ms": timing["p50_ms"],
        "p95_ms": timing["p95_ms"],
        "p99_ms": timing["p99_ms"],
        "tiles_per_s": timing["tiles_per_s"],
        "peak_vram_gib": artifact["peak_vram_gib"],
        "accuracy": val["accuracy"],
        "macro_f1": val["macro_f1"],
        "hazard_recall_any_class": val["hazard_recall_any_class"],
        "ece_uniform": val["ece_uniform"],
        "nll": val["nll"],
        "per_class_recall": val["per_class_recall"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=scoring.LOCK)
    parser.add_argument("--out", type=Path, default=S2_ARTIFACTS)
    args = parser.parse_args()
    lock = load_json(args.lock)
    args.out.mkdir(parents=True, exist_ok=True)
    common = scoring.common_header(args.lock, gate="S2")

    status: dict[str, str] = {}
    measured: dict[str, Measured] = {}
    for row in ROWS:
        if not (row.build / "run_meta.json").exists():
            status[row.name] = "pending"
            continue
        result = measure(row, lock, common)
        result.artifact["parity"] = parity_for(row, result, measured, status)
        measured[row.name] = result
        status[row.name] = "measured"
        (args.out / f"{row.name}_eval.json").write_text(
            json.dumps(result.artifact, indent=1) + "\n", encoding="utf-8"
        )

    _, val_labels = scoring.locked_labels(lock, "val_eval")
    events = scoring.locked_events(lock, "val_eval")
    reference = measured[REFERENCE]
    deltas: dict[str, Any] = {}
    for name, result in measured.items():
        if name == REFERENCE:
            continue
        for kind, clusters in (("tile", None), ("event_cluster", events)):
            deltas[f"{name}_minus_{REFERENCE}_{kind}"] = {
                field: list(
                    paired_bootstrap_delta(
                        scoring.statistic(result.val_probs, val_labels, field),
                        scoring.statistic(reference.val_probs, val_labels, field),
                        len(val_labels),
                        resamples=scoring.RESAMPLES,
                        seed=scoring.SEED,
                        clusters=clusters,
                    )
                )
                for field in FIELDS
            }

    comparison = {
        **common,
        "rows": {
            row.name: {"status": status[row.name]}
            | (
                {"platform": measured[row.name].artifact["platform"]}
                if row.name in measured
                else {}
            )
            for row in ROWS
        },
        "summary": {name: summary_of(m.artifact) for name, m in measured.items()},
        "parity": {name: m.artifact["parity"] for name, m in measured.items()},
        "paired_deltas_vs_adapted_bf16_val_eval_ci95": deltas,
    }
    (args.out / "comparison.json").write_text(
        json.dumps(comparison, indent=1) + "\n", encoding="utf-8"
    )

    for row in ROWS:
        if row.name not in measured:
            print(f"{row.name}: pending (no run_meta.json in {portable(str(row.build))})")
            continue
        artifact = measured[row.name].artifact
        v = artifact["metrics"]["val_eval"]
        print(
            f"{row.name}: acc {v['accuracy']:.4f} F1 {v['macro_f1']:.4f} "
            f"hazard recall {v['hazard_recall_any_class']:.4f} ECE {v['ece_uniform']:.4f} "
            f"p50 {artifact['timing_rule1']['p50_ms']:.2f} ms"
        )
        for label, par in artifact["parity"].items():
            val = par["val_eval"]
            print(
                f"  parity {label} vs {par['reference']} (val_eval): "
                f"argmax flip {val['argmax_flip_rate']:.4f} "
                f"({round(val['argmax_flip_rate'] * len(val_labels))} of {len(val_labels)}), "
                f"max abs {val['max_abs_error']:.4f}, mean KL {val['kl_mean']:.2e}"
            )
    print(f"wrote {args.out}/comparison.json")


if __name__ == "__main__":
    main()
