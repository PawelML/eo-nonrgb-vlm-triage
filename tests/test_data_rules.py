"""Labelling rule, group assignment and SAR scaling (CPU only)."""

from __future__ import annotations

import numpy as np
import pytest

from eo_triage.data import sar, taxonomy
from eo_triage.data.splits import assert_no_leakage, assign_groups, leakage


@pytest.mark.parametrize(
    ("valid", "flood", "label", "reason"),
    [
        (0.89, 0.0, None, "low_valid_fraction"),
        (0.90, 0.0, 0, "ok"),
        (1.0, 0.0049, 0, "ok"),
        (1.0, 0.005, None, "ambiguous_flood_fraction"),
        (1.0, 0.0199, None, "ambiguous_flood_fraction"),
        (1.0, 0.02, 1, "ok"),
        (1.0, 0.1999, 1, "ok"),
        (1.0, 0.20, 2, "ok"),
        (1.0, 1.0, 2, "ok"),
    ],
)
def test_label_rule_boundaries(valid: float, flood: float, label: int | None, reason: str) -> None:
    decision = taxonomy.label_tile(valid, flood)
    assert decision.label == label
    assert decision.reason == reason


def test_label_rule_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        taxonomy.label_tile(1.1, 0.0)
    with pytest.raises(ValueError):
        taxonomy.label_tile(1.0, -0.1)


def test_raw_tile_bytes() -> None:
    assert taxonomy.RAW_TILE_BYTES == 256 * 256 * 2 * 2 == 262_144


def test_assign_groups_is_deterministic_and_complete() -> None:
    groups = {f"country-{i}": 10 + i for i in range(30)}
    first = assign_groups(groups, val_fraction=0.2, cal_fraction=0.15)
    second = assign_groups(
        dict(reversed(list(groups.items()))), val_fraction=0.2, cal_fraction=0.15
    )
    assert first == second
    assert set(first) == set(groups)
    total = sum(groups.values())
    by_split = {s: sum(groups[g] for g, x in first.items() if x == s) for s in set(first.values())}
    assert by_split["val_eval"] >= 0.2 * total
    assert by_split["cal_fit"] >= 0.15 * total
    assert by_split["train_adapt"] > 0


def test_assign_groups_rejects_bad_fractions() -> None:
    with pytest.raises(ValueError):
        assign_groups({"a": 1}, val_fraction=0.6, cal_fraction=0.5)


def test_leakage_detects_shared_group() -> None:
    rows = [
        {"sample_id": "a", "file_sha256": "1", "scene_group_id": "X", "event_id": "E1"},
        {"sample_id": "b", "file_sha256": "2", "scene_group_id": "X", "event_id": "E2"},
    ]
    rows[0]["split"] = "train_adapt"
    rows[1]["split"] = "val_eval"
    assert leakage(rows)["scene_group_id"] == ["X"]
    with pytest.raises(AssertionError):
        assert_no_leakage(rows)


def test_to_db_and_invalid_pixels() -> None:
    linear = np.array([[[1.0, 0.1], [0.0, np.nan]], [[0.01, 0.001], [0.5, 0.5]]], dtype=np.float32)
    db = sar.to_db(linear)
    assert db[0, 0, 0] == pytest.approx(0.0)
    assert db[0, 0, 1] == pytest.approx(-10.0)
    assert db[1, 0, 0] == pytest.approx(-20.0)
    assert db[0, 1, 0] == sar.DB_FLOOR  # VV is zero -> invalid
    assert db[1, 1, 1] == sar.DB_FLOOR  # VV is NaN -> invalid (both bands)
    assert sar.valid_mask(linear).tolist() == [[True, True], [False, False]]


def test_false_color_fixed_ranges() -> None:
    vv_db, vh_db = -12.5, -18.5  # mid-range VV; VH = -32 + 13.5; ratio 6 dB
    linear = np.zeros((2, 4, 4), dtype=np.float32)
    linear[0] = 10 ** (vv_db / 10)
    linear[1] = 10 ** (vh_db / 10)
    linear[:, 0, 0] = 0.0
    rgb = sar.false_color(linear)
    assert rgb.shape == (4, 4, 3) and rgb.dtype == np.uint8
    assert tuple(rgb[1, 1]) == (128, 128, 102)  # 0.5*255, 13.5/27*255, 6/15*255 (rounded)
    assert tuple(rgb[0, 0]) == (0, 0, 0)
    png = sar.png_bytes(rgb)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert sar.png_bytes(rgb) == png


def test_baseline_input_constants() -> None:
    linear = np.ones((2, 2, 2), dtype=np.float32)  # 0 dB everywhere
    x = sar.baseline_input(linear)
    assert x[0, 0, 0] == pytest.approx((0.0 - sar.DB_CENTER[0]) / sar.DB_SCALE)
    assert x[1, 0, 0] == pytest.approx((0.0 - sar.DB_CENTER[1]) / sar.DB_SCALE)


def test_country_groups_join_shared_countries() -> None:
    from eo_triage.data.splits import country_groups

    groups = country_groups(
        ["Belgium", "Belgium, Netherlands", "Netherlands", "Finland", "Finland, Sweden", "Peru"]
    )
    assert groups["Belgium"] == groups["Netherlands"] == "Belgium+Netherlands"
    assert groups["Belgium, Netherlands"] == "Belgium+Netherlands"
    assert groups["Finland"] == groups["Finland, Sweden"] == "Finland+Sweden"
    assert groups["Peru"] == "Peru"
    chained = country_groups(["A, B", "B, C", "D"])
    assert chained["A, B"] == chained["B, C"] == "A+B+C"
    assert chained["D"] == "D"
