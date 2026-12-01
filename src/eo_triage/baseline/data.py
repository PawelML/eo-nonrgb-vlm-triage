"""Record and tile access for the frozen eo-triage-v1 splits, plus the internal holdout.

The internal holdout is carved out of `train_adapt` only, by whole scene group, so that model
selection never looks at `cal_fit` or `val_eval`.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eo_triage.data.splits import SPLITS, hash_rank
from eo_triage.data.taxonomy import TILE

INTERNAL_SALT = "eo-triage-v1-internal"
"""Salt for ordering scene groups inside `train_adapt` (distinct from the three-way split salt)."""


def load_records(root: Path, split: str) -> list[dict[str, Any]]:
    """Read `<root>/<split>.jsonl`; every record must carry `split == split`."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    path = root / f"{split}.jsonl"
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: record is not a JSON object")
            if record.get("split") != split:
                raise ValueError(
                    f"{path}:{line_no}: split {record.get('split')!r} does not match {split!r}"
                )
            records.append(record)
    return records


def load_tile(
    root: Path, record: Mapping[str, Any], *, verify: bool = True
) -> npt.NDArray[np.float32]:
    """Read one (2, TILE, TILE) linear sigma-nought tile; optionally check its SHA-256 first."""
    path = root / str(record["tile_relpath"])
    data = path.read_bytes()
    if verify:
        digest = hashlib.sha256(data).hexdigest()
        expected = str(record["file_sha256"])
        if digest != expected:
            raise ValueError(f"sha256 mismatch for {path}: got {digest}, expected {expected}")
    array = np.load(io.BytesIO(data), allow_pickle=False)
    if array.shape != (2, TILE, TILE):
        raise ValueError(f"{path}: expected shape (2, {TILE}, {TILE}), got {array.shape}")
    return np.asarray(array, dtype=np.float32)


def internal_holdout(
    records: list[dict[str, Any]], fraction: float = 0.15
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split `train_adapt` records into (fit, holdout) by whole `scene_group_id`.

    Groups are taken in `hash_rank(group, salt=INTERNAL_SALT)` order until the holdout holds at
    least `fraction` of the records. Record order is preserved within each part.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in (0, 1)")
    if not records:
        raise ValueError("no records")
    for record in records:
        if record.get("split") != "train_adapt":
            raise ValueError(
                "internal holdout is taken from train_adapt only, got split "
                f"{record.get('split')!r}"
            )
    counts: dict[str, int] = {}
    for record in records:
        group = str(record["scene_group_id"])
        counts[group] = counts.get(group, 0) + 1
    target = fraction * len(records)
    held: set[str] = set()
    held_count = 0
    for group in sorted(counts, key=lambda g: hash_rank(g, INTERNAL_SALT)):
        if held_count >= target:
            break
        held.add(group)
        held_count += counts[group]
    fit = [r for r in records if str(r["scene_group_id"]) not in held]
    holdout = [r for r in records if str(r["scene_group_id"]) in held]
    if not fit:
        raise ValueError("the internal holdout would take every scene group")
    return fit, holdout
