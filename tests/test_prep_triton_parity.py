# Copied from basal-omni-inference-opt (same author, Apache-2.0) at commit e292235:
# tests/test_triton_prep_parity.py (synthetic tests only). Only import paths changed.
"""Rule 2 parity of the fused Triton image-prep kernel (B2 work item 3).

Synthetic tests: the kernel against the NumPy port of PyTorch's fixed-point resize and against the
processor class, on many sizes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from eo_triage.prep.resample_weights import resize_uint8, target_size

torch: Any = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


def patches(image: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    height, width, _ = image.shape
    grid = image.reshape(height // 16, 16, width // 16, 16, 3).transpose(0, 2, 1, 3, 4)
    out = np.zeros((2520, 768), dtype=np.float32)
    out[: grid.shape[0] * grid.shape[1]] = grid.reshape(-1, 768).astype(np.float32) * np.float32(
        0.00392156862745098
    )
    return out


def test_kernel_matches_the_fixed_point_port_on_many_sizes() -> None:
    from eo_triage.prep.gemma4_image_prep import Gemma4ImagePrep

    rng = np.random.default_rng(7)
    sizes = [(224, 224), (300, 1000), (1000, 300), (720, 1280), (97, 131), (2000, 1500), (48, 48)]
    images = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in sizes]
    out = Gemma4ImagePrep("cuda", torch.float32)(images)
    for i, image in enumerate(images):
        expected = patches(resize_uint8(image, *target_size(*image.shape[:2])))
        assert np.array_equal(out.pixel_values[i].cpu().numpy(), expected)
        height, width = target_size(*image.shape[:2])
        columns, rows = width // 16, height // 16
        positions = out.position_ids[i].cpu().numpy()
        assert out.num_soft_tokens[i] == rows * columns // 9
        assert positions[columns + 1].tolist() == [1, 1] and positions[columns - 1].tolist() == [
            columns - 1,
            0,
        ]
        assert np.all(positions[rows * columns :] == -1)


def test_kernel_matches_the_processor_class_on_odd_sizes() -> None:
    from PIL import Image
    from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor

    from eo_triage.prep.gemma4_image_prep import Gemma4ImagePrep

    rng = np.random.default_rng(11)
    sizes = [(97, 131), (2000, 1500), (333, 777), (1080, 1920), (50, 600)]
    arrays = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in sizes]
    images = [Image.fromarray(array) for array in arrays]
    enc = Gemma4ImageProcessor()(images=images, max_soft_tokens=280, return_tensors="pt")
    out = Gemma4ImagePrep("cuda", torch.float32)(arrays)
    assert torch.equal(out.pixel_values.cpu(), enc["pixel_values"])
    assert torch.equal(out.position_ids.cpu(), enc["image_position_ids"])
