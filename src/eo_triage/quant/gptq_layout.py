# Copied from basal-omni-inference-opt src/basal_opt/quant/gptq_layout.py (commit e292235), Apache-2.0.  # noqa: E501
"""Exact INT4 layout conversion: compressed-tensors ``pack-quantized`` → AutoGPTQ.

Both layouts hold the same symmetric 4-bit codes; only the packing differs, so the
conversion is lossless and the dequantized weights are bit-identical.

- compressed-tensors (``pack-quantized``, symmetric ``int``): ``weight_packed`` is
  ``[out, in // 8]`` int32. Each int32 holds eight consecutive *input* columns of one
  output row, least-significant nibble first, stored as ``code + 8`` (codes in -8..7).
  ``weight_scale`` is ``[out, in // group]``.
- AutoGPTQ (``quant_method: gptq``): ``qweight`` is ``[in // 8, out]`` int32, eight
  consecutive input rows per int32, least-significant nibble first, stored as
  ``code + zero`` with ``zero = 8``. ``qzeros`` is ``[in // group, out // 8]`` with every
  nibble 8 (``0x88888888``), ``scales`` is ``[in // group, out]``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

PACK = 8
OFFSET = 8
ZERO_WORD = np.int32(np.uint32(0x88888888).view(np.int32))
_SHIFTS = np.arange(0, 32, 4, dtype=np.uint32)


def _check_codes(codes: npt.NDArray[np.int8]) -> None:
    if codes.dtype != np.int8 or codes.ndim != 2:
        raise ValueError("codes must be a 2-D int8 array")
    if codes.size and (int(np.min(codes)) < -OFFSET or int(np.max(codes)) > OFFSET - 1):
        raise ValueError("codes must lie in -8..7")


def unpack_compressed(packed: npt.NDArray[np.int32], in_features: int) -> npt.NDArray[np.int8]:
    """``weight_packed [out, in // 8]`` → signed codes ``[out, in]``."""
    if packed.dtype != np.int32 or packed.ndim != 2 or packed.shape[1] * PACK != in_features:
        raise ValueError("packed must be int32 [out, in // 8]")
    words = packed.view(np.uint32)[:, :, None]
    nibbles = (words >> _SHIFTS) & np.uint32(0xF)
    rows = nibbles.reshape(packed.shape[0], in_features).astype(np.int16) - OFFSET
    codes: npt.NDArray[np.int8] = rows.astype(np.int8)
    return codes


def pack_gptq(codes: npt.NDArray[np.int8]) -> npt.NDArray[np.int32]:
    """Signed codes ``[out, in]`` → AutoGPTQ ``qweight [in // 8, out]``."""
    _check_codes(codes)
    out_features, in_features = codes.shape
    if in_features % PACK:
        raise ValueError("in_features must be a multiple of 8")
    nibbles = (codes.T.astype(np.int16) + OFFSET).astype(np.uint32)
    grouped = nibbles.reshape(in_features // PACK, PACK, out_features) << _SHIFTS[None, :, None]
    words = np.zeros((in_features // PACK, out_features), dtype=np.uint32)
    for j in range(PACK):
        words |= grouped[:, j, :]
    qweight: npt.NDArray[np.int32] = words.view(np.int32)
    return qweight


def unpack_gptq(qweight: npt.NDArray[np.int32]) -> npt.NDArray[np.int8]:
    """AutoGPTQ ``qweight [in // 8, out]`` → signed codes ``[out, in]`` (zero point 8)."""
    if qweight.dtype != np.int32 or qweight.ndim != 2:
        raise ValueError("qweight must be int32 [in // 8, out]")
    words = qweight.view(np.uint32)[:, None, :]
    nibbles = (words >> _SHIFTS[None, :, None]) & np.uint32(0xF)
    rows = nibbles.reshape(qweight.shape[0] * PACK, qweight.shape[1]).astype(np.int16) - OFFSET
    codes: npt.NDArray[np.int8] = np.ascontiguousarray(rows.astype(np.int8).T)
    return codes


def gptq_zeros(groups: int, out_features: int) -> npt.NDArray[np.int32]:
    """Symmetric zero points (8 in every nibble), ``[groups, out // 8]``."""
    if out_features % PACK:
        raise ValueError("out_features must be a multiple of 8")
    return np.full((groups, out_features // PACK), ZERO_WORD, dtype=np.int32)
