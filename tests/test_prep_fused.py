"""Fused tile prep (Gate S2): the media contract against basal's decoder, and GPU parity.

The CPU test runs anywhere basal, PIL, torch and triton are installed. The GPU tests carry their own
`gpu` marker (not a module marker, so the CPU test is not deselected) and skip without CUDA.
"""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
import pytest

from eo_triage.data import sar


def _has_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


requires_cuda = pytest.mark.skipif(not _has_cuda(), reason="needs CUDA")


def test_media_matches_basal_decoder() -> None:
    pytest.importorskip("basal")
    pytest.importorskip("PIL")
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from basal import media as basal_media

    from eo_triage.prep import fused

    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    entry = {"type": "image", "data": base64.b64encode(sar.png_bytes(rgb)).decode("ascii")}
    images, audio, kinds = basal_media.decode([entry], ("image",))

    media = fused.media(rgb)
    assert len(images) == 1
    assert media["images"][0].mode == images[0].mode == "RGB"
    assert np.array_equal(np.asarray(media["images"][0]), np.asarray(images[0]))
    assert media["kinds"] == kinds == ["image"]
    assert media["audio"] == audio == []
    assert media["max_soft_tokens"] == basal_media.detail_tokens("default")


def _edge_tiles() -> list[np.ndarray[Any, Any]]:
    rng = np.random.default_rng(5)
    random_tile = np.exp(rng.uniform(np.log(1e-6), np.log(10.0), size=(2, 256, 256)))
    edge_tile = random_tile.astype(np.float32).copy()
    values = np.asarray([np.nan, np.inf, -np.inf, 0.0, -3.0, 1e-4], dtype=np.float32)
    flat = edge_tile.reshape(-1)  # a view, so the writes below land in edge_tile
    positions = rng.choice(flat.size, size=values.size * 10, replace=False)
    flat[positions] = np.tile(values, 10)
    return [random_tile.astype(np.float32), edge_tile]


@pytest.mark.gpu
@requires_cuda
@pytest.mark.parametrize("index", [0, 1])
def test_composite_equals_false_color(index: int) -> None:
    from eo_triage.prep.sar_composite import SarComposite

    linear = _edge_tiles()[index]
    assert np.array_equal(SarComposite().host(linear), sar.false_color(linear))


@pytest.mark.gpu
@requires_cuda
def test_serving_processor_matches_reference_and_falls_back() -> None:
    torch: Any = pytest.importorskip("torch")
    from PIL import Image
    from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor

    from eo_triage.prep.fused import FusedTilePrep

    rng = np.random.default_rng(9)
    image = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    reference = Gemma4ImageProcessor()(images=[image], max_soft_tokens=280, return_tensors="pt")

    fused = FusedTilePrep(Gemma4ImageProcessor, host_output=True)
    with fused.serving() as prep:
        out = Gemma4ImageProcessor()(images=[image], max_soft_tokens=280, return_tensors="pt")
        assert prep.calls == 1
        assert prep.fallbacks == 0
        assert out["pixel_values"].device.type == "cpu"
        assert out["pixel_values"].dtype == torch.bfloat16
        assert torch.equal(out["pixel_values"], reference["pixel_values"].to(torch.bfloat16))
        assert torch.equal(out["image_position_ids"], reference["image_position_ids"])

        Gemma4ImageProcessor()(images=[image], max_soft_tokens=70, return_tensors="pt")
        assert prep.fallbacks == 1
