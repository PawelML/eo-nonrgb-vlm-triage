"""Every commit ID recorded in the evidence resolves, directly or through the commit map.

Copied from basal-omni-inference-opt tests/test_commit_provenance.py (commit e4824de),
with this repository's commit fields and map size.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "docs" / "provenance" / "commit-map.tsv"
# Fields that record a commit of this repository (not upstream or model revisions).
KEYS = {
    "git_commit",
    "run_git_commit",
    "export_git_commit",
    "soak_git_commit",
    "fresh_git_commit",
}
# Records made from a working tree with uncommitted files, each with the reason. The base
# commit must still resolve; any other "-dirty" record fails the test.
DIRTY = {
    # S4 two-threshold fit: the only uncommitted file was its input frozen_fit.json, written by
    # the preceding fit step; both were committed together in 27c3b66 (code unchanged).
    "fd025a8d1a0da3a2109f7528b114d0f9373d9f15-dirty",
}


def commit_map() -> dict[str, str]:
    rows = [line.split("\t") for line in MAP.read_text().splitlines() if not line.startswith("#")]
    return {old: new for old, new, _ in rows}


def recorded() -> set[str]:
    found: set[str] = set()

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, key)
        elif isinstance(value, str) and key in KEYS and value:
            found.add(value)

    for path in (ROOT / "artifacts").rglob("*.json"):
        walk(json.loads(path.read_text()))
    return found


def in_history(sha: str) -> bool:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True
    )
    return out.returncode == 0


def test_map_is_complete_and_unique() -> None:
    mapping = commit_map()
    assert len(mapping) == 103
    assert len(set(mapping.values())) == len(mapping)
    assert all(len(h) == 40 for pair in mapping.items() for h in pair)


def base_ids() -> set[str]:
    return {sha.removesuffix("-dirty") if sha in DIRTY else sha for sha in recorded()}


def test_recorded_commits_are_full_ids() -> None:
    assert recorded()
    assert all(len(sha) == 40 for sha in base_ids())


def test_dirty_records_are_known() -> None:
    assert {sha for sha in recorded() if sha.endswith("-dirty")} == DIRTY


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the git history")
def test_every_recorded_commit_resolves() -> None:
    mapping = commit_map()
    unresolved = [sha for sha in base_ids() if not in_history(mapping.get(sha, sha))]
    assert not unresolved, unresolved


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the git history")
def test_every_mapped_commit_exists() -> None:
    missing = [new for new in commit_map().values() if not in_history(new)]
    assert not missing, missing[:5]
