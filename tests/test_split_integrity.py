"""Zero-leakage contract of the frozen eo-triage-v1 lockfile (CPU only, runs from a fresh clone).

The lockfile is committed; the tiles are not. When the built dataset is present locally (set
`EO_TRIAGE_DATA` to its folder), the JSONL records are also checked against the lockfile.
"""

from __future__ import annotations

import json
import os
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest

from eo_triage.data import taxonomy
from eo_triage.data.splits import SPLITS, assert_no_leakage, leakage
from eo_triage.provenance import sha256_file

LOCK = Path(__file__).resolve().parents[1] / "benchmarks" / "frozen" / "eo-triage-v1.lock.json"
FIELDS = ("sample_id", "file_sha256", "scene_group_id", "event_id", "label")


@pytest.fixture(scope="module")
def lock() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(LOCK.read_text(encoding="utf-8"))
    return data


def records(lock: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for split in SPLITS:
        for sample in lock["splits"][split]["samples"]:
            rows.append({**dict(zip(FIELDS, sample, strict=True)), "split": split})
    return rows


def test_no_sample_hash_group_or_event_shared_across_splits(lock: dict[str, Any]) -> None:
    rows = records(lock)
    assert_no_leakage(rows)
    for key, shared in leakage(rows).items():
        assert shared == [], key


def test_group_lists_are_pairwise_disjoint(lock: dict[str, Any]) -> None:
    for a, b in combinations(SPLITS, 2):
        assert not set(lock["splits"][a]["groups"]) & set(lock["splits"][b]["groups"])
        assert not set(lock["splits"][a]["events"]) & set(lock["splits"][b]["events"])


def test_no_country_in_two_splits(lock: dict[str, Any]) -> None:
    """Groups are country components ("A+B"): no single country may appear in two splits."""
    countries = {
        split: {c for group in lock["splits"][split]["groups"] for c in group.split("+")}
        for split in SPLITS
    }
    for a, b in combinations(SPLITS, 2):
        assert not countries[a] & countries[b], (a, b, countries[a] & countries[b])


def test_no_duplicate_ids_or_hashes_anywhere(lock: dict[str, Any]) -> None:
    rows = records(lock)
    assert len({r["sample_id"] for r in rows}) == len(rows)
    assert len({r["file_sha256"] for r in rows}) == len(rows)


def test_split_sizes_and_hazard_support(lock: dict[str, Any]) -> None:
    splits = lock["splits"]
    assert splits["cal_fit"]["count"] >= 400
    assert splits["val_eval"]["count"] >= 600
    assert splits["val_eval"]["hazard_count"] >= 100
    for split in SPLITS:
        s = splits[split]
        assert s["count"] == len(s["samples"])
        assert sum(s["class_counts"].values()) == s["count"]
        hazards = sum(1 for sample in s["samples"] if sample[4] in taxonomy.HAZARD)
        assert hazards == s["hazard_count"]


def test_lock_records_the_pre_registered_rule(lock: dict[str, Any]) -> None:
    rule = lock["rule"]
    assert rule["classes"] == list(taxonomy.CLASSES)
    assert rule["hazard_classes"] == list(taxonomy.HAZARD)
    assert rule["min_valid_fraction"] == taxonomy.MIN_VALID_FRACTION
    assert rule["no_flood_below"] == taxonomy.NO_FLOOD_BELOW
    assert rule["minor_from"] == taxonomy.MINOR_FROM
    assert rule["major_from"] == taxonomy.MAJOR_FROM
    assert rule["raw_tile_bytes"] == taxonomy.RAW_TILE_BYTES
    assert "hydro" not in lock["source"]["layers_used"]


@pytest.mark.skipif("EO_TRIAGE_DATA" not in os.environ, reason="built dataset not available")
def test_local_records_match_the_lock(lock: dict[str, Any]) -> None:
    root = Path(os.environ["EO_TRIAGE_DATA"])
    for split in SPLITS:
        path = root / f"{split}.jsonl"
        assert sha256_file(path) == lock["splits"][split]["records_sha256"]
        local = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert [[r[f] for f in FIELDS] for r in local] == lock["splits"][split]["samples"]
        assert all(r["split"] == split for r in local)
