# Adapted from basal-omni-inference-opt benchmarks/scripts/build_w4a16.py (commit e292235), Apache-2.0.  # noqa: E501
"""The W4A16 GPTQ recipe for the Gemma 4 E4B decoder (llm-compressor), and the KV-sharing hook.

Only the decoder's `Linear` layers are quantized (INT4 weights, symmetric, group 128,
Marlin-compatible). The vision and audio towers, their projectors, the per-layer embedding (PLE)
path and the tied embedding / `lm_head` stay BF16. Modules are selected by type with an ignore list,
not by name, because vLLM renames modules when it loads a checkpoint.
"""

from __future__ import annotations

from collections import UserDict
from typing import Any

KEEP_BF16 = [
    "lm_head",
    "re:.*vision_tower.*",
    "re:.*audio_tower.*",
    "re:.*embed_vision.*",
    "re:.*embed_audio.*",
    "re:.*per_layer.*",
]
DECODER_ATTENTION_MODULES = 42
RECIPE = {
    "algorithm": "GPTQ",
    "scheme": "W4A16",
    "targets": "Linear",
    "actorder": "static",
    "dampening_frac": 0.01,
    "block_size": 128,
    "ignore": KEEP_BF16,
}


def gptq_modifier() -> Any:
    """The GPTQ modifier for `RECIPE` (needs llm-compressor, i.e. the quantization environment)."""
    from llmcompressor.modifiers.quantization import GPTQModifier

    return GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=KEEP_BF16,
        actorder="static",
        dampening_frac=0.01,
        block_size=128,
    )


def share_kv_per_sample(model: Any, samples: int) -> list[list[int]]:
    """Give Gemma 4's KV-shared layers the K/V of the same calibration sample.

    Layers past the KV-sharing point read the K/V that an earlier layer writes into a
    `shared_kv_states` dict. llm-compressor's sequential pipeline traces the model, bakes that
    dict into each layer's subgraph as a fresh literal and runs one layer over every sample before
    the next, so the write is lost. Every attention module instead gets the dict of the sample it
    is processing. The pipeline feeds each layer all samples in loader order on every pass, so the
    module's own call count modulo the sample count identifies the sample. Returns the per-module
    call counters, so the caller can check that every module saw whole passes.
    """
    stores: list[UserDict[str, Any]] = [UserDict() for _ in range(samples)]
    counters = []
    for _name, module in model.named_modules():
        if type(module).__name__ != "Gemma4TextAttention":
            continue
        calls = [0]
        counters.append(calls)

        def swap(
            _module: Any, args: Any, kwargs: dict[str, Any], calls: list[int] = calls
        ) -> tuple[Any, dict[str, Any]]:
            if kwargs["hidden_states"].device.type == "meta":
                return args, kwargs
            kwargs["shared_kv_states"] = stores[calls[0] % samples]
            calls[0] += 1
            return args, kwargs

        module.register_forward_pre_hook(swap, with_kwargs=True)
    if len(counters) != DECODER_ATTENTION_MODULES:
        raise RuntimeError(
            f"expected {DECODER_ATTENTION_MODULES} decoder attention modules, found {len(counters)}"
        )
    return counters
