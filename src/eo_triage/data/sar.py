"""Radiometric preprocessing contract for Sentinel-1 VV/VH tiles (NumPy only, Python 3.10 safe).

Every model sees the same physical scaling, fixed in ADR-0001 and independent of the tile, the
scene and the split (no per-image percentile stretch), so a probability means the same thing on
every orbit:

- backscatter is converted from linear sigma-nought to dB (`10 log10`, floored at `DB_FLOOR`);
- the VLM gets a false-colour 8-bit composite: red = VV dB, green = VH dB, blue = VV - VH (the
  cross-polarisation ratio in dB), each clipped to a fixed range and scaled to 0..255; invalid
  pixels are black;
- the non-VLM baseline gets the two dB bands, centred and scaled by fixed constants.
"""

from __future__ import annotations

import io

import numpy as np
import numpy.typing as npt
from PIL import Image

FloatArray = npt.NDArray[np.float32]

DB_FLOOR = -40.0
VV_DB_RANGE = (-25.0, 0.0)
VH_DB_RANGE = (-32.0, -5.0)
RATIO_DB_RANGE = (0.0, 15.0)

DB_CENTER = (-12.0, -19.0)
DB_SCALE = 6.0
"""Baseline input: (dB - center) / scale per band; fixed constants, not fitted on any split."""


def valid_mask(linear: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    """Pixels where both bands are finite and strictly positive."""
    if linear.ndim != 3 or linear.shape[0] != 2:
        raise ValueError("expected a (2, H, W) VV/VH array")
    finite = np.isfinite(linear).all(axis=0)
    with np.errstate(invalid="ignore"):
        positive = (linear > 0).all(axis=0)
    return np.asarray(finite & positive)


def to_db(linear: npt.NDArray[np.floating]) -> FloatArray:
    """Linear sigma-nought (2, H, W) -> dB, invalid pixels set to `DB_FLOOR`."""
    valid = valid_mask(linear)
    safe = np.where(valid[None], linear, 1.0).astype(np.float64)
    db = 10.0 * np.log10(np.maximum(safe, 10.0 ** (DB_FLOOR / 10.0)))
    db = np.where(valid[None], db, DB_FLOOR)
    return np.asarray(db, dtype=np.float32)


def _scale(values: FloatArray, low: float, high: float) -> npt.NDArray[np.uint8]:
    scaled = (np.clip(values, low, high) - low) / (high - low) * 255.0
    return np.asarray(np.rint(scaled), dtype=np.uint8)


def false_color(linear: npt.NDArray[np.floating]) -> npt.NDArray[np.uint8]:
    """(2, H, W) linear VV/VH -> (H, W, 3) uint8 composite (R=VV dB, G=VH dB, B=VV-VH dB)."""
    db = to_db(linear)
    valid = valid_mask(linear)
    rgb = np.stack(
        [
            _scale(db[0], *VV_DB_RANGE),
            _scale(db[1], *VH_DB_RANGE),
            _scale(db[0] - db[1], *RATIO_DB_RANGE),
        ],
        axis=-1,
    )
    rgb[~valid] = 0
    return rgb


def png_bytes(rgb: npt.NDArray[np.uint8]) -> bytes:
    """Deterministic PNG encoding of an (H, W, 3) uint8 image."""
    buffer = io.BytesIO()
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected an (H, W, 3) uint8 image")
    Image.fromarray(rgb).save(buffer, format="PNG", optimize=False, compress_level=6)
    return buffer.getvalue()


def baseline_input(linear: npt.NDArray[np.floating]) -> FloatArray:
    """(2, H, W) linear -> (2, H, W) float32 normalised dB for the non-VLM baseline."""
    db = to_db(linear)
    center = np.asarray(DB_CENTER, dtype=np.float32)[:, None, None]
    return np.asarray((db - center) / DB_SCALE, dtype=np.float32)
