# Copied from basal-omni-inference-opt (same author, Apache-2.0) at commit e292235:
# tests/test_resample_weights.py. Only import paths changed.
import numpy as np
import pytest

from eo_triage.prep.resample_weights import bicubic_aa_weights, resize_uint8, target_size

# Target sizes the pinned processor produced for every frozen v2 image size (checked in B2).
V2_TARGETS = {
    (224, 224): (768, 768),
    (384, 384): (768, 768),
    (384, 512): (672, 912),
    (512, 768): (624, 960),
    (768, 1024): (672, 912),
    (720, 1280): (576, 1056),
}


@pytest.mark.parametrize(("source", "target"), V2_TARGETS.items())
def test_target_size_matches_the_processor(
    source: tuple[int, int], target: tuple[int, int]
) -> None:
    assert target_size(*source) == target
    height, width = target
    assert (height // 16) * (width // 16) <= 2520 and height % 48 == width % 48 == 0


@pytest.mark.parametrize(("in_size", "out_size"), [(224, 768), (1280, 1056), (720, 576), (5, 5)])
def test_weights_are_normalized_int16_fixed_point(in_size: int, out_size: int) -> None:
    axis = bicubic_aa_weights(in_size, out_size)
    assert np.abs(axis.weights).max() < 2**15
    sums = axis.weights.sum(axis=1)
    assert np.all(np.abs(sums - 2**axis.precision) <= axis.taps)
    stops = axis.start[:, None] + np.arange(axis.taps)[None, :]
    assert np.all(axis.weights[stops >= in_size] == 0) and int(np.min(axis.start)) >= 0


def test_equal_sizes_are_the_identity() -> None:
    image = np.random.default_rng(0).integers(0, 256, (37, 53, 3), dtype=np.uint8)
    for axis in (0, 1):
        weights = bicubic_aa_weights(image.shape[axis], image.shape[axis])
        assert np.all(weights.weights.max(axis=1) == 2**weights.precision)
    from eo_triage.prep.resample_weights import resample_axis

    assert np.array_equal(resample_axis(image, 1, 53), image)


def test_constant_image_stays_constant() -> None:
    image = np.full((50, 70, 3), 173, dtype=np.uint8)
    assert np.all(resize_uint8(image, 96, 144) == 173)
    assert np.all(resize_uint8(image, 31, 29) == 173)


def test_too_thin_images_are_refused() -> None:
    with pytest.raises(ValueError):
        target_size(4, 4000)
