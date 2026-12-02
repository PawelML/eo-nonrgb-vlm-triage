"""The basal vLLM media path (vLLM 0.31.0) with the single-pass option readout (Gate S2).

Same request, prompt and option codes as the eager runner (`basal_runner`); only the engine
differs. basal asks vLLM for one generated token restricted to the option codes with
`logprobs_mode="processed_logprobs"`, so the returned values are log-softmax over the options: they
differ from the eager raw option logits by one constant per tile, which the softmax, the scorer and
the centered parity metrics all remove.

Runs only in the vLLM environment (`/data/eo-nonrgb-vlm-triage/venv-vllm`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from basal import server

from eo_triage.vlm.basal_runner import Scored, prepare

MAX_MODEL_LEN = 1024
EXTENSION = "eo_triage.vlm.vllm_metrics.WorkerMetrics"


def load_server(
    checkpoint: Path, *, kv_cache_bytes: int | None, quantization: str | None = None
) -> Any:
    """basal `--mode vllm --media on`, one option order, BF16 activations, with the memory RPCs.

    `kv_cache_bytes` replaces vLLM's 0.90 GPU-memory reservation with an explicit KV pool, so the
    worker's peak allocation reflects what serving needs. `quantization` (e.g. "fp8") asks vLLM to
    quantize the BF16 checkpoint's weights when it loads them (online quantization).
    """
    flags = server.parser().parse_args(
        [
            "--model",
            str(checkpoint),
            "--mode",
            "vllm",
            "--media",
            "on",
            "--orders",
            "1",
            "--dtype",
            "bfloat16",
            "--device",
            "cuda",
            "--host",
            "127.0.0.1",
            "--gpu-memory",
            "0.90",
            "--max-len",
            str(MAX_MODEL_LEN),
        ]
    )
    from vllm import LLM

    original_init = LLM.__init__

    def initialize(instance: Any, *positional: Any, **keyword: Any) -> None:
        if "worker_extension_cls" in keyword:
            raise RuntimeError("the metrics extension would replace a model extension")
        if kv_cache_bytes:
            keyword["kv_cache_memory_bytes"] = kv_cache_bytes
        if quantization:
            keyword["quantization"] = quantization
        original_init(instance, *positional, **keyword, worker_extension_cls=EXTENSION)

    with patch.object(LLM, "__init__", initialize):
        return server.Server(flags)


def rpc(srv: Any, method: str) -> list[Any]:
    """Call a `WorkerMetrics` method in every vLLM worker."""
    return list(srv.backend.llm.collective_rpc(method))


def score(srv: Any, body: dict[str, Any]) -> Scored:
    """One engine call: option-code log-probabilities, their token IDs, stock probabilities."""
    captured: list[tuple[float, ...]] = []
    original = srv.backend._generate

    def generate(reqs: Any, ids_list: Sequence[Sequence[int]]) -> Any:
        results = original(reqs, ids_list)
        for (_probs, output), ids in zip(results, ids_list, strict=True):
            values = output.outputs[0].logprobs[0]
            if set(ids) != set(values):
                raise RuntimeError("vLLM returned a different option token set")
            captured.append(tuple(float(values[token].logprob) for token in ids))
        return results

    messages, ids, media, kind, count = prepare(srv, body)
    with patch.object(srv.backend, "_generate", generate):
        ((probs, _, _),) = srv.backend.run_media(
            [messages],
            ids,
            media["images"],
            media["audio"],
            media["max_soft_tokens"],
            srv.context[0] if getattr(srv, "context", None) else None,
        )
    temperature = float(server.temperature(srv.cal, kind, count))
    calibrated = server.temper(torch.tensor(probs), temperature)
    (logprobs,) = captured
    (option_ids,) = ids
    if len(logprobs) != count:
        raise RuntimeError("option count differs from the readout")
    return Scored(
        logprobs,
        tuple(int(i) for i in option_ids),
        tuple(float(x) for x in calibrated.tolist()),
        temperature,
    )
