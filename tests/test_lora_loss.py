"""CPU checks for the S1 training loss (needs the `server` extra for basal / torch)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("basal")
lora = pytest.importorskip("eo_triage.vlm.lora")


def test_weighted_ce_scales_by_target_class_weight() -> None:
    logits = torch.tensor([2.0, 0.5, -1.0])
    weights = torch.tensor([0.5, 1.0, 3.0])
    plain = torch.nn.functional.cross_entropy(logits[None], torch.tensor([2]))
    assert math.isclose(
        float(lora.weighted_ce(logits, 2, weights)), 3.0 * float(plain), rel_tol=1e-6
    )
    assert math.isclose(
        float(lora.weighted_ce(logits, 0, weights)),
        0.5 * float(torch.nn.functional.cross_entropy(logits[None], torch.tensor([0]))),
        rel_tol=1e-6,
    )


def test_class_weights_mean_one_over_data() -> None:
    labels = [0] * 60 + [1] * 30 + [2] * 10
    w = lora.class_weights(labels, 3, "inv_sqrt")
    assert math.isclose(sum(w[y] for y in labels) / len(labels), 1.0, rel_tol=1e-9)
    assert w[0] < w[1] < w[2]
    assert lora.class_weights(labels, 3, "none") == [1.0, 1.0, 1.0]
