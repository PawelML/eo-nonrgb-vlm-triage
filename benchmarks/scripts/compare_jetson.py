# Copied from basal-omni-inference-opt benchmarks/scripts/compare_jetson.py (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.  # noqa: E501
"""S4: compare the Jetson option logits with the S2 vLLM W4A16 row and the S1 adapted BF16 row.

Reads a collection record written by `run_jetson.py` and its option-logits .npz (checked against
the record's SHA-256). Rows are matched by `sample_id` in order; the Jetson scores may cover only a
prefix of the split (`--limit`, the smoke check). Parity uses each tile's centred logits, so a
per-tile constant does not change the result (softmax over the three options is invariant to it):
mean and p99 KL(reference || Jetson), the largest centred difference, and top-1 flips.

Pre-declared checks (S4 spec): smoke (`--limit 20`) mean KL against `vllm_w4a16` <= 0.01; the
full `cal_fit` (every row) top-1 flip rate against `vllm_w4a16` <= 5%. The held-out parity report
is produced by `score_s3.py --parity`. Labels in the score archives are never read.

This is a CPU-side computation on the workstation. Its artifact records `platform` as where it ran
(`rtx3090_server`) and the score archive's own platform as `scores_platform`.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eo_triage.eval import scoring
from eo_triage.eval.parity import JETSON_FLIP_RATE_MAX, compare_scores
from eo_triage.provenance import command_line, portable, sha256_file

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / scoring.LOCK
BUILD = Path("/data/eo-nonrgb-vlm-triage/build")
SMOKE_KL_MAX = 0.01


def load_scores(path: Path) -> tuple[list[str], np.ndarray]:
    """Sample IDs and logits of an option-logits archive (labels are not read)."""
    with np.load(path, allow_pickle=False) as data:
        samples = data["sample_ids"]
        if samples.ndim != 1:
            raise ValueError(f"{path}: sample IDs must be one-dimensional")
        ids = [str(s) for s in samples]
        logits = scoring.checked_logits(data["logits"], len(ids))
    return ids, logits


def require_workstation() -> None:
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError(
            f"this comparison runs on the x86_64 workstation, got {platform.machine()}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, type=Path, help="run_jetson.py record")
    parser.add_argument(
        "--scores", type=Path, help="option-logits .npz (default: the path in the record)"
    )
    parser.add_argument("--split", required=True, choices=("cal_fit", "val_eval"))
    parser.add_argument("--limit", type=int, help="require exactly N Jetson decisions (smoke)")
    parser.add_argument("--build", type=Path, default=BUILD, help="build root with s1/ and s2/")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.split == "val_eval":
        raise SystemExit("use score_s3.py --parity to report val_eval parity in the scoring pass")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    require_workstation()
    record = json.loads(args.collection.read_text())
    if record["split"] != args.split:
        raise ValueError(f"collection is for {record['split']}, not {args.split}")
    scores_path = args.scores or Path(record["option_logprobs"]["path"]).expanduser()
    if sha256_file(scores_path) != record["option_logprobs"]["sha256"]:
        raise ValueError(f"{scores_path} does not match the collection record")
    jetson_ids, jetson = load_scores(scores_path)
    n = len(jetson_ids)
    if args.limit is None:
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        locked_ids, _ = scoring.locked_labels(lock, "cal_fit")
        if jetson_ids != locked_ids:
            raise ValueError("Jetson sample IDs must match the locked cal_fit order and count")
    elif n != args.limit:
        raise ValueError(f"expected exactly {args.limit} Jetson rows, got {n}")

    references = {
        "vllm_w4a16": args.build / "s2" / "vllm_w4a16" / f"{args.split}_logits.npz",
        "adapted_bf16": args.build / "s1" / "vlm" / f"{args.split}_logits.npz",
    }
    parity: dict[str, dict[str, float | int]] = {}
    reference_sources: dict[str, dict[str, Any]] = {}
    full_rows = 0
    for name, path in references.items():
        ref_ids, ref_logits = load_scores(path)
        expected = ref_ids if args.limit is None else ref_ids[:n]
        if expected != jetson_ids:
            raise ValueError(f"{name}: sample IDs do not match the Jetson scores")
        parity[name] = compare_scores(ref_logits[:n], jetson)
        reference_sources[name] = {
            "path": portable(str(path)),
            "sha256": sha256_file(path),
            "rows": len(ref_ids),
        }
        full_rows = len(ref_ids)

    checks: dict[str, bool] = {}
    if args.limit is not None:
        checks["smoke_mean_kl_vs_vllm_w4a16_le_0_01"] = (
            parity["vllm_w4a16"]["kl_mean"] <= SMOKE_KL_MAX
        )
    else:
        checks["cal_fit_top1_flip_rate_vs_vllm_w4a16_le_5_percent"] = (
            parity["vllm_w4a16"]["top1_flip_rate"] <= JETSON_FLIP_RATE_MAX
        )

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "gate": "S4",
        "platform": "rtx3090_server",
        "scores_platform": record["platform"],
        "git_commit": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software": {"python": sys.version.split()[0], "numpy": np.__version__},
        "reproduction_command": command_line(),
        "split": args.split,
        "decisions": n,
        "full_split_decisions": full_rows,
        "sources": {
            "jetson": {
                "collection": portable(str(args.collection)),
                "scores": portable(str(scores_path)),
                "sha256": sha256_file(scores_path),
                "git_commit": record["git_commit"],
                "power": record["power"],
            },
            **reference_sources,
        },
        "parity": parity,
        "checks": checks,
        "passed": all(checks.values()) if checks else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"parity": parity, "checks": checks}, indent=1))


if __name__ == "__main__":
    main()
