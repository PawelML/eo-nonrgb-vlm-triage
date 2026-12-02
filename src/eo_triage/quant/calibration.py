"""The one seeded split of `cal_fit` into quantizer-calibration tiles and check tiles (Gate S2).

Quantizer calibration reads only the calibration part; parity checks made before any `val_eval`
read use only the check part, so no check is scored on the tiles that calibrated the quantizer.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

CALIBRATION_TILES = 256
SEED = 20261202


def split_cal_fit(
    records: Sequence[dict[str, Any]], count: int = CALIBRATION_TILES, seed: int = SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(calibration, check)``: a seeded split stratified by ``label``.

    Each class gets ``round(count * share)`` tiles; the rounding remainder goes to the largest
    class.
    Both parts keep the input's order. Every record must come from ``cal_fit``.
    """
    if any(r["split"] != "cal_fit" for r in records):
        raise ValueError("the quantizer calibration split takes cal_fit records only")
    if not 0 < count < len(records):
        raise ValueError(f"count must be in (0, {len(records)}), got {count}")
    by_label: dict[int, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_label[int(record["label"])].append(index)
    labels = sorted(by_label)
    quotas = {label: round(count * len(by_label[label]) / len(records)) for label in labels}
    largest = max(labels, key=lambda label: len(by_label[label]))
    quotas[largest] += count - sum(quotas.values())
    rng = random.Random(seed)
    chosen: set[int] = set()
    for label in labels:
        group = sorted(by_label[label], key=lambda i: records[i]["sample_id"])
        rng.shuffle(group)
        chosen.update(group[: quotas[label]])
    calibration = [r for i, r in enumerate(records) if i in chosen]
    check = [r for i, r in enumerate(records) if i not in chosen]
    return calibration, check
