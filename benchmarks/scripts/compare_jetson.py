# Copied from basal-omni-inference-opt benchmarks/scripts/compare_jetson.py (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.  # noqa: E501
"""S4: compare the Jetson option logits with the S2 vLLM W4A16 row and the S1 adapted BF16 row.

Reads a collection record written by `run_jetson.py` and its option-logits .npz (checked against
the record's SHA-256). Rows are matched by `sample_id` in order; the Jetson scores may cover only a
prefix of the split (`--limit`, the smoke check). Parity uses each tile's centred logits, so a
per-tile constant does not change the result (softmax over the three options is invariant to it):
mean and p99 KL(reference || Jetson), the largest centred difference, and top-1 flips.

Pre-declared checks (S4 spec): smoke (`--limit 20`) mean KL against `vllm_w4a16` <= 0.01; the
full `cal_fit` (every row) top-1 flip rate against `vllm_w4a16` <= 5%. `val_eval` is reported only
after the frozen Jetson fit is committed and unmodified (`artifacts/s4/frozen_fit.json`); the
guard refuses to run otherwise. Labels are never read.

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

from eo_triage.eval.parity import logit_parity
from eo_triage.provenance import command_line, portable, sha256_file

REPO = Path(__file__).resolve().parents[2]
FROZEN_FIT = Path("artifacts/s4/frozen_fit.json")
BUILD = Path("/data/eo-nonrgb-vlm-triage/build")
SMOKE_KL_MAX = 0.01
FLIP_RATE_MAX = 0.05


def compare_scores(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float | int]:
    """Parity of two (N, K) option-logit arrays on each row's centred logits."""
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    parity = logit_parity(ref, cand)
    ref_c = ref - ref.mean(axis=1, keepdims=True)
    cand_c = cand - cand.mean(axis=1, keepdims=True)
    flips = int(np.count_nonzero(np.argmax(ref_c, axis=1) != np.argmax(cand_c, axis=1)))
    n = int(ref.shape[0])
    return {
        "decisions": n,
        "top1_flips": flips,
        "top1_flip_rate": flips / n,
        "kl_mean": parity["kl_mean"],
        "kl_p99": parity["kl_p99"],
        "largest_centred_difference": parity["max_abs_error"],
        "rmse_centred": parity["rmse"],
    }


def load_scores(path: Path) -> tuple[list[str], np.ndarray]:
    """Sample IDs and logits of an option-logits archive (labels are not read)."""
    with np.load(path, allow_pickle=False) as data:
        ids = [str(s) for s in data["sample_ids"].tolist()]
        logits = np.asarray(data["logits"], dtype=np.float64)
    return ids, logits


def require_workstation() -> None:
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError(
            f"this comparison runs on the x86_64 workstation, got {platform.machine()}"
        )


def require_frozen_fit() -> None:
    """`val_eval` only after the frozen Jetson fit is committed and unmodified."""

    def git(*args: str) -> int:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True).returncode

    if git("ls-files", "--error-unmatch", str(FROZEN_FIT)) != 0:
        raise SystemExit(f"refusing val_eval: {FROZEN_FIT} is not tracked by git")
    if git("diff", "--quiet", "--", str(FROZEN_FIT)) != 0 or (
        git("diff", "--quiet", "--cached", "--", str(FROZEN_FIT)) != 0
    ):
        raise SystemExit(f"refusing val_eval: {FROZEN_FIT} has uncommitted changes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, type=Path, help="run_jetson.py record")
    parser.add_argument(
        "--scores", type=Path, help="option-logits .npz (default: the path in the record)"
    )
    parser.add_argument("--split", required=True, choices=("cal_fit", "val_eval"))
    parser.add_argument("--limit", type=int, help="compare only the first N decisions (smoke)")
    parser.add_argument("--build", type=Path, default=BUILD, help="build root with s1/ and s2/")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require_workstation()
    if args.split == "val_eval":
        require_frozen_fit()
    record = json.loads(args.collection.read_text())
    if record["split"] != args.split:
        raise ValueError(f"collection is for {record['split']}, not {args.split}")
    scores_path = args.scores or Path(record["option_logprobs"]["path"])
    if sha256_file(scores_path) != record["option_logprobs"]["sha256"]:
        raise ValueError(f"{scores_path} does not match the collection record")
    jetson_ids, jetson = load_scores(scores_path)
    if args.limit is not None:
        jetson_ids, jetson = jetson_ids[: args.limit], jetson[: args.limit]
    n = len(jetson_ids)

    references = {
        "vllm_w4a16": args.build / "s2" / "vllm_w4a16" / f"{args.split}_logits.npz",
        "adapted_bf16": args.build / "s1" / "vlm" / f"{args.split}_logits.npz",
    }
    parity: dict[str, dict[str, float | int]] = {}
    reference_sources: dict[str, dict[str, Any]] = {}
    full_rows = 0
    for name, path in references.items():
        ref_ids, ref_logits = load_scores(path)
        if ref_ids[:n] != jetson_ids:
            raise ValueError(f"{name}: sample IDs are not the Jetson scores' order")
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
    if args.split == "cal_fit" and n == full_rows:
        checks["cal_fit_top1_flip_rate_vs_vllm_w4a16_le_5_percent"] = (
            parity["vllm_w4a16"]["top1_flip_rate"] <= FLIP_RATE_MAX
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
