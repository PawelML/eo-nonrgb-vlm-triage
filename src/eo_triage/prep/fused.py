"""Fused GPU tile preparation served inside the pinned engines (Gate S2 tile-prep kernel).

Reference path, per tile: false colour (NumPy) -> PNG encode -> base64 request -> basal decodes the
PNG to a PIL image -> the processor resizes, rescales and patchifies on the CPU.

Fused path: the linear tile goes to the GPU once; `SarComposite` builds the composite there and the
composite comes back (192 KiB) as the PIL image the engine would have decoded, so PNG encode and
decode disappear; the swapped image processor runs the copied `Gemma4ImagePrep` kernels (bit-exact
resize, rescale, patches) and returns BF16 `pixel_values`. Text, tokenization, the chat template
and the model are unchanged.

For a 256 x 256 RGB PNG, basal's decode is `Image.open(...).convert("RGB")` (no thumbnail, EXIF or
alpha step applies), so `media()` reproduces its result exactly; `tests/test_prep_fused.py` checks
this against basal's own decoder. The composite and BF16 `pixel_values` are bit-identical to the
reference, so the model input is identical.

Engines: eager (basal's processor in this process; `pixel_values` stay on the GPU, the engine's own
`.to(device, bfloat16)` is then a no-op) and vLLM (the processor runs in the front-end process and
its output is serialized to the engine core, so `pixel_values` are returned on the host).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import torch

from eo_triage.prep.gemma4_image_prep import MAX_PATCHES, Gemma4ImagePrep
from eo_triage.prep.sar_composite import SarComposite

PREP_MODES = ("reference", "fused")


def media(rgb: npt.NDArray[np.uint8]) -> dict[str, Any]:
    """What basal's `media_of` returns for one PNG of this composite at the default detail."""
    from basal.media import detail_tokens
    from PIL import Image

    return {
        "images": [Image.fromarray(rgb)],
        "audio": [],
        "kinds": ["image"],
        "max_soft_tokens": detail_tokens("default"),
        "detail": "default",
    }


class FusedTilePrep:
    """GPU composite plus a swapped image processor, for one engine process."""

    def __init__(self, processor_class: type, *, host_output: bool):
        self.processor_class = processor_class
        self.host_output = host_output
        self.composite = SarComposite("cuda")
        self.prep = Gemma4ImagePrep("cuda", torch.bfloat16)
        self.calls = 0
        self.fallbacks = 0

    def image(self, linear: npt.NDArray[np.floating]) -> npt.NDArray[np.uint8]:
        return self.composite.host(linear)

    @contextmanager
    def serving(self) -> Iterator[FusedTilePrep]:
        """Swap the image processor class's `__call__` for the kernels while the block runs."""
        from transformers.feature_extraction_utils import BatchFeature
        from transformers.image_utils import make_flat_list_of_images

        original = self.processor_class.__call__
        fused = self

        def call(processor: Any, images: Any = None, **kwargs: Any) -> Any:
            flat: list[Any] = make_flat_list_of_images(images) if images is not None else []  # type: ignore[assignment]
            budget = kwargs.get("max_soft_tokens") or processor.max_soft_tokens
            if not flat or budget * 9 != MAX_PATCHES or not all(_is_rgb(i) for i in flat):
                fused.fallbacks += 1
                return original(processor, images, **kwargs)
            out = fused.prep([np.asarray(image) for image in flat])
            pixels, positions = out.pixel_values, out.position_ids
            if fused.host_output:
                pixels, positions = pixels.cpu(), positions.cpu()
            fused.calls += 1
            return BatchFeature(
                data={
                    "pixel_values": pixels,
                    "image_position_ids": positions,
                    "num_soft_tokens_per_image": out.num_soft_tokens,
                }
            )

        with patch.object(self.processor_class, "__call__", call):
            yield self


def _is_rgb(image: Any) -> bool:
    return getattr(image, "mode", None) == "RGB"


@contextmanager
def fused_media(srv: Any, rgb: npt.NDArray[np.uint8]) -> Iterator[None]:
    """Serve this composite as the request's decoded media (the request carries no PNG)."""
    decoded = media(rgb)
    with patch.object(srv, "media_of", lambda body, pol=None: decoded):
        yield
