"""`scoring.load_aligned`: archives with labels (checked) and board archives without labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eo_triage.eval import scoring


def _lock() -> dict[str, Any]:
    samples = [["a", 0, 0, "e1", 0], ["b", 0, 0, "e1", 2], ["c", 0, 0, "e2", 1]]
    return {"splits": {"cal_fit": {"samples": samples}}}


def test_without_labels_takes_locked_order(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    logits = np.array([[3.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    np.savez(path, sample_ids=np.array(["c", "a", "b"]), logits=logits)
    out = scoring.load_aligned(path, "cal_fit", False, _lock())
    assert out[:, 0].tolist() == [1.0, 2.0, 3.0]


def test_with_labels_and_prefix_is_checked(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    ids = np.array(["a", "b", "c"])
    logits = np.eye(3)
    np.savez(
        path, cal_fit_sample_ids=ids, cal_fit_labels=np.array([0, 2, 1]), cal_fit_logits=logits
    )
    assert np.array_equal(scoring.load_aligned(path, "cal_fit", True, _lock()), logits)
    np.savez(path, sample_ids=ids, labels=np.array([0, 1, 1]), logits=logits)
    with pytest.raises(ValueError, match="labels differ"):
        scoring.load_aligned(path, "cal_fit", False, _lock())


@pytest.mark.parametrize("ids", [["a", "b", "z"], ["a", "b", "b", "c"], ["a", "b"]])
def test_checks_id_coverage_before_accessing_logits(tmp_path: Path, ids: list[str]) -> None:
    path = tmp_path / "x.npz"
    # This logits member cannot be loaded with allow_pickle=False.
    np.savez(path, sample_ids=np.array(ids), logits=np.array([None], dtype=object))
    with pytest.raises(ValueError, match="cover exactly"):
        scoring.load_aligned(path, "cal_fit", False, _lock())


@pytest.mark.parametrize(
    ("logits", "message"),
    [
        (np.zeros((2, 3)), "shape"),
        (np.zeros((4, 3)), "shape"),
        (np.zeros((3, 2)), "shape"),
        (np.full((3, 3), np.nan), "finite"),
        (np.full((3, 3), -np.inf), "finite"),
        (np.full((3, 3), complex(0, np.inf)), "finite"),
    ],
)
def test_scoring_loaders_reject_invalid_logits(
    tmp_path: Path, logits: np.ndarray, message: str
) -> None:
    path = tmp_path / "x.npz"
    np.savez(path, sample_ids=np.array(["a", "b", "c"]), labels=[0, 2, 1], logits=logits)
    with pytest.raises(ValueError, match=message):
        scoring.load_aligned(path, "cal_fit", False, _lock())
    with pytest.raises(ValueError, match=message):
        scoring.load_npz_split(path, "cal_fit", False)
