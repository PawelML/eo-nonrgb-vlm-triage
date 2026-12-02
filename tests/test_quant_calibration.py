from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from eo_triage.quant.calibration import split_cal_fit


def _records(counts: dict[int, int], split: str = "cal_fit") -> list[dict[str, Any]]:
    out = []
    for label, n in counts.items():
        out += [
            {"sample_id": f"s{label}_{i:04d}", "label": label, "split": split} for i in range(n)
        ]
    return out


def test_split_is_stratified_disjoint_and_complete() -> None:
    records = _records({0: 675, 1: 310, 2: 9})
    calibration, check = split_cal_fit(records)
    assert len(calibration) == 256 and len(check) == 738
    ids_cal = {r["sample_id"] for r in calibration}
    ids_check = {r["sample_id"] for r in check}
    assert not ids_cal & ids_check
    assert ids_cal | ids_check == {r["sample_id"] for r in records}
    counts = Counter(r["label"] for r in calibration)
    assert counts == {0: 174, 1: 80, 2: 2}


def test_split_is_deterministic_and_seed_dependent() -> None:
    records = _records({0: 60, 1: 30, 2: 10})
    first = split_cal_fit(records, count=20)
    assert first == split_cal_fit(list(records), count=20)
    assert first != split_cal_fit(records, count=20, seed=1)


def test_split_refuses_other_splits() -> None:
    with pytest.raises(ValueError, match="cal_fit"):
        split_cal_fit(_records({0: 10, 1: 10}, split="val_eval"), count=4)
