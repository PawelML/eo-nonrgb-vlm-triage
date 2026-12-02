"""Logit parity between a reference (BF16) and a candidate (quantised or compiled) model."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

JETSON_FLIP_RATE_MAX = 0.05
SPOT_FLIP_RATE_MAX = 0.02  # S5 spot check: top-1 flips <= 2% (docs/specs/s5-summary.md, section 2)


def _log_softmax(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted = x - np.max(x, axis=1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))


def logit_parity(reference: npt.ArrayLike, candidate: npt.ArrayLike) -> dict[str, float]:
    """Compare two ``(N, K)`` logit arrays after centering each row by its mean.

    Returns ``max_abs_error`` and ``rmse`` on the centered logits, ``kl_mean`` and ``kl_p99``
    for ``KL(softmax(ref) || softmax(cand))`` per row, and ``argmax_flip_rate``.
    """
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.ndim != 2 or ref.shape != cand.shape:
        raise ValueError(
            f"reference and candidate must share shape (N, K), got {ref.shape} vs {cand.shape}"
        )
    if ref.shape[0] == 0 or ref.shape[1] < 2:
        raise ValueError("need at least one row and K >= 2")
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))):
        raise ValueError("logits must be finite")

    ref_c = ref - np.mean(ref, axis=1, keepdims=True)
    cand_c = cand - np.mean(cand, axis=1, keepdims=True)
    diff = ref_c - cand_c

    log_p = _log_softmax(ref_c)
    log_q = _log_softmax(cand_c)
    kl = np.sum(np.exp(log_p) * (log_p - log_q), axis=1)

    flips = np.argmax(ref_c, axis=1) != np.argmax(cand_c, axis=1)
    return {
        "max_abs_error": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "kl_mean": float(np.mean(kl)),
        "kl_p99": float(np.percentile(kl, 99)),
        "argmax_flip_rate": float(np.mean(flips)),
    }


# Moved from benchmarks/scripts/compare_jetson.py, adapted from basal-omni-inference-opt
# benchmarks/scripts/compare_jetson.py (commit e292235), Apache-2.0.
def compare_scores(reference: npt.ArrayLike, candidate: npt.ArrayLike) -> dict[str, float | int]:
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


def spot_parity(
    reference_ids: Sequence[object],
    reference_logits: npt.ArrayLike,
    ids: Sequence[object],
    logits: npt.ArrayLike,
    max_flip_rate: float,
) -> tuple[dict[str, float | int], bool]:
    """Compare a run on the first ``len(ids)`` tiles with a reference archive, by locked order.

    The reference must hold at least as many rows as the run, and its first rows must carry the
    same ``sample_ids`` in the same order; otherwise a ``ValueError`` is raised. Returns the
    :func:`compare_scores` dict and whether its ``top1_flip_rate`` is at most ``max_flip_rate``.
    """
    n = len(ids)
    if n == 0:
        raise ValueError("spot parity needs at least one tile")
    ref_ids = [str(x) for x in reference_ids]
    run_ids = [str(x) for x in ids]
    if len(ref_ids) < n:
        raise ValueError(f"reference holds {len(ref_ids)} rows, the run needs {n}")
    if ref_ids[:n] != run_ids:
        raise ValueError("reference sample_ids differ from the run's sample_ids in locked order")
    ref = np.asarray(reference_logits, dtype=np.float64)
    result = compare_scores(ref[:n], logits)
    return result, bool(result["top1_flip_rate"] <= max_flip_rate)
