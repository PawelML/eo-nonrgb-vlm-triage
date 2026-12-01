"""Three-split assignment by geographic group and the zero-leakage checks.

Every tile of one country goes to the same split, so no event, scene, river basin or acquisition
is shared between `train_adapt`, `cal_fit` and `val_eval`. The order in which countries are
considered comes from a salted SHA-256, fixed in ADR-0001 before any split was read.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations

SPLITS = ("train_adapt", "cal_fit", "val_eval")
SALT = "eo-triage-v1"

LEAKAGE_KEYS = ("sample_id", "file_sha256", "scene_group_id", "event_id")
"""Record fields that must never be shared by two splits."""


def hash_rank(key: str, salt: str = SALT) -> str:
    """A stable pseudo-random sort key for `key`."""
    return hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()


def assign_groups(
    tiles_per_group: Mapping[str, int],
    *,
    val_fraction: float,
    cal_fraction: float,
    salt: str = SALT,
) -> dict[str, str]:
    """Group -> split. Groups are taken in salted-hash order: `val_eval` is filled until it holds
    `val_fraction` of all tiles, then `cal_fit` until `cal_fraction`, and the rest is `train_adapt`.
    """
    if not 0 < val_fraction < 1 or not 0 < cal_fraction < 1 or val_fraction + cal_fraction >= 1:
        raise ValueError("fractions must be positive and leave room for train_adapt")
    total = sum(tiles_per_group.values())
    if total <= 0:
        raise ValueError("no tiles")
    assignment: dict[str, str] = {}
    filled = {"val_eval": 0, "cal_fit": 0}
    for group in sorted(tiles_per_group, key=lambda g: hash_rank(g, salt)):
        count = tiles_per_group[group]
        if filled["val_eval"] < val_fraction * total:
            split = "val_eval"
        elif filled["cal_fit"] < cal_fraction * total:
            split = "cal_fit"
        else:
            split = "train_adapt"
        if split in filled:
            filled[split] += count
        assignment[group] = split
    return assignment


def leakage(records: Iterable[Mapping[str, object]]) -> dict[str, list[str]]:
    """For each leakage key, the values found in more than one split (empty lists mean no leak)."""
    seen: dict[str, dict[str, set[str]]] = {key: {s: set() for s in SPLITS} for key in LEAKAGE_KEYS}
    for record in records:
        split = record["split"]
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        for key in LEAKAGE_KEYS:
            seen[key][str(split)].add(str(record[key]))
    shared: dict[str, list[str]] = {}
    for key in LEAKAGE_KEYS:
        found: set[str] = set()
        for a, b in combinations(SPLITS, 2):
            found |= seen[key][a] & seen[key][b]
        shared[key] = sorted(found)
    return shared


def assert_no_leakage(records: Sequence[Mapping[str, object]]) -> None:
    shared = {key: values for key, values in leakage(records).items() if values}
    if shared:
        preview = {key: values[:5] for key, values in shared.items()}
        raise AssertionError(f"values shared across splits: {preview}")


def countries_of(field: str) -> list[str]:
    """The countries of one event's `country` field ("A, B, C" lists every affected country)."""
    names = [name.strip() for name in field.split(",")]
    if not all(names):
        raise ValueError(f"empty country name in {field!r}")
    return names


def country_groups(fields: Iterable[str]) -> dict[str, str]:
    """Map each event `country` field to its geography group: the connected component of countries
    that ever appear together in one event, named by its sorted countries joined with "+".

    "Belgium" and "Belgium, Netherlands" share Belgium, so both map to "Belgium+Netherlands" and
    can never land in different splits.
    """
    parent: dict[str, str] = {}

    def find(name: str) -> str:
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    unique = sorted(set(fields))
    for field in unique:
        first, *rest = countries_of(field)
        for other in rest:
            a, b = find(first), find(other)
            if a != b:
                parent[max(a, b)] = min(a, b)
        find(first)
    members: dict[str, list[str]] = {}
    for name in parent:
        members.setdefault(find(name), []).append(name)
    label = {root: "+".join(sorted(names)) for root, names in members.items()}
    return {field: label[find(countries_of(field)[0])] for field in unique}
