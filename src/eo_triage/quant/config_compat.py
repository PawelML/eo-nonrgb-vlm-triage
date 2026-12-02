# Copied from basal-omni-inference-opt src/basal_opt/quant/config_compat.py (commit e292235), Apache-2.0.  # noqa: E501
"""Gemma 4 config translation for exporters pinned to an older transformers.

Newer transformers write the full-attention head size of Gemma 4 as ``per_layer_config``
(``{"5": {"head_dim": 512}, ...}``, one entry per ``full_attention`` layer). They build
exactly that from the older ``global_head_dim`` field. transformers 5.14.1 (pinned by
TensorRT-Edge-LLM 0.10.0) cannot validate ``per_layer_config``, and Edge-LLM reads
``global_head_dim``. ``to_global_head_dim`` is the exact inverse; it refuses anything else.
"""

from __future__ import annotations

import copy
from typing import Any


def to_global_head_dim(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a Gemma 4 ``config.json`` with ``per_layer_config`` folded back."""
    out = copy.deepcopy(config)
    text = out["text_config"]
    overrides = text.pop("per_layer_config", None)
    if overrides is None:
        return out
    full = [i for i, kind in enumerate(text["layer_types"]) if kind == "full_attention"]
    if sorted(int(k) for k in overrides) != full:
        raise ValueError("per_layer_config does not cover exactly the full-attention layers")
    values = {tuple(sorted(v.items())) for v in overrides.values()}
    if len(values) != 1:
        raise ValueError("full-attention layers differ from each other")
    ((key, head_dim),) = next(iter(values))
    if key != "head_dim":
        raise ValueError(f"unsupported per-layer override {key!r}")
    text["global_head_dim"] = int(head_dim)
    return out
