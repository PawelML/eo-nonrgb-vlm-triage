"""CPU-only tests for the non-VLM baselines on a tiny synthetic eo-triage-v1-shaped dataset."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from eo_triage.baseline.cnn import build_resnet18
from eo_triage.baseline.data import internal_holdout, load_records, load_tile
from eo_triage.baseline.features import FEATURE_NAMES, fit_logistic, tile_features
from eo_triage.data.splits import SPLITS, assert_no_leakage


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _make_dataset(root: Path, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
    """Three splits, distinct countries, two scene groups per country, real sha256 per tile."""
    rng = np.random.default_rng(seed)
    layout = {
        "train_adapt": [("ALPHA", "a1"), ("ALPHA", "a2"), ("BRAVO", "b1"), ("BRAVO", "b2")],
        "cal_fit": [("CHARLIE", "c1")],
        "val_eval": [("DELTA", "d1")],
    }
    all_records: dict[str, list[dict[str, Any]]] = {}
    for split, groups in layout.items():
        records: list[dict[str, Any]] = []
        for country, event in groups:
            for index in range(3):
                tile = rng.uniform(1e-3, 0.5, size=(2, 256, 256)).astype(np.float32)
                data = _npy_bytes(tile)
                rel = f"tiles/{split}_{country}_{event}_{index}.npy"
                (root / "tiles").mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(data)
                records.append(
                    {
                        "sample_id": f"{split}-{country}-{event}-{index}",
                        "split": split,
                        "scene_group_id": country,
                        "event_id": event,
                        "label": index % 3,
                        "tile_relpath": rel,
                        "file_sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
        all_records[split] = records
        with (root / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
    return all_records


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, dict[str, list[dict[str, Any]]]]:
    return tmp_path, _make_dataset(tmp_path)


def test_load_records_reads_every_split(
    dataset: tuple[Path, dict[str, list[dict[str, Any]]]],
) -> None:
    root, expected = dataset
    for split in SPLITS:
        records = load_records(root, split)
        assert [r["sample_id"] for r in records] == [r["sample_id"] for r in expected[split]]
    assert_no_leakage([r for split in SPLITS for r in load_records(root, split)])


def test_load_records_rejects_wrong_split_field(tmp_path: Path) -> None:
    _make_dataset(tmp_path)
    bad = {"sample_id": "x", "split": "train_adapt", "scene_group_id": "Z", "event_id": "z"}
    with (tmp_path / "cal_fit.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match="does not match"):
        load_records(tmp_path, "cal_fit")


def test_load_tile_verifies_sha256(dataset: tuple[Path, dict[str, list[dict[str, Any]]]]) -> None:
    root, records = dataset
    record = records["train_adapt"][0]
    tile = load_tile(root, record)
    assert tile.shape == (2, 256, 256)
    assert tile.dtype == np.float32

    tampered = dict(record, file_sha256="0" * 64)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_tile(root, tampered)
    assert load_tile(root, tampered, verify=False).shape == (2, 256, 256)


def test_internal_holdout_is_group_disjoint_and_train_only(
    dataset: tuple[Path, dict[str, list[dict[str, Any]]]],
) -> None:
    root, records = dataset
    train = load_records(root, "train_adapt")
    fit, holdout = internal_holdout(train, fraction=0.15)
    assert fit and holdout
    assert len(fit) + len(holdout) == len(train)
    assert len(holdout) >= 0.15 * len(train)
    fit_groups = {r["scene_group_id"] for r in fit}
    holdout_groups = {r["scene_group_id"] for r in holdout}
    assert fit_groups.isdisjoint(holdout_groups)
    assert {r["sample_id"] for r in fit}.isdisjoint({r["sample_id"] for r in holdout})

    with pytest.raises(ValueError, match="train_adapt only"):
        internal_holdout(records["cal_fit"], fraction=0.15)
    with pytest.raises(ValueError):
        internal_holdout(train, fraction=1.0)


def test_tile_features_shape_and_values() -> None:
    rng = np.random.default_rng(1)
    tile = rng.uniform(1e-3, 0.5, size=(2, 256, 256)).astype(np.float32)
    features = tile_features(tile)
    assert features.shape == (len(FEATURE_NAMES),)
    assert features.dtype == np.float64
    assert np.all(np.isfinite(features))
    # Fractions lie in [0, 1]; VV below -15 dB is a superset of VV below -21 dB.
    assert np.all((features[:6] >= 0) & (features[:6] <= 1))
    assert features[0] >= features[1] >= features[2]


def test_tile_features_without_valid_pixels_is_zero() -> None:
    tile = np.zeros((2, 256, 256), dtype=np.float32)
    tile[0, :, :] = np.nan
    features = tile_features(tile)
    assert features.shape == (len(FEATURE_NAMES),)
    assert np.array_equal(features, np.zeros(len(FEATURE_NAMES)))


def test_logistic_learns_separable_toy_problem() -> None:
    rng = np.random.default_rng(0)
    centers = np.array([[-3.0, 0.0], [0.0, 3.0], [3.0, 0.0]])
    labels = np.repeat(np.arange(3), 40)
    features = centers[labels] + rng.normal(0.0, 0.3, size=(labels.size, 2))
    model = fit_logistic(features, labels, num_classes=3)
    predictions = model.logits(features).argmax(axis=1)
    assert float((predictions == labels).mean()) == 1.0


def test_logistic_standardises_with_training_statistics_only() -> None:
    features = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]])
    labels = np.array([0, 0, 1, 1])
    model = fit_logistic(features, labels, num_classes=2)
    assert np.allclose(model.mean, [2.5, 5.0])
    assert model.scale[1] == 1.0  # constant feature maps to zero, no division by zero
    assert np.all(np.isfinite(model.logits(features)))


def test_resnet18_output_shape_on_cpu() -> None:
    torch.manual_seed(0)
    model = build_resnet18(in_channels=2, num_classes=3)
    model.eval()
    x = torch.zeros((2, 2, 256, 256), dtype=torch.float32)
    with torch.no_grad():
        out = model(x)
    assert tuple(out.shape) == (2, 3)
    conv = model.conv1
    assert isinstance(conv, torch.nn.Conv2d)
    assert conv.in_channels == 2
    assert conv.kernel_size == (7, 7)
    assert conv.stride == (2, 2)
