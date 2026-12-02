"""Single-pass closed-option triage with the pinned basal engine (basal-omni-1.0-mini, eager, BF16).

`prepare`, `capture` and the direct eager call are copied from basal-omni-inference-opt
`benchmarks/scripts/run_bf16.py` (commit e292235, same author, Apache-2.0), where they were
verified against the served HTTP path on 800 decisions. The engine builds the model's format-2
prompt, prefills `{"answer": "` and reads the option-code logits at the last prompt position: one
forward per tile, no decoding.

Requires the `server` extra and a CUDA GPU. Not imported by the CPU test suite.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from basal import server
from basal.prompt import media_messages
from basal.readout import CodeReadout

MODEL_ID = "Remek/basal-omni-1.0-mini"
MODEL_REVISION = "7aa563b413674ddf2418ff85395aff74a12128d3"
WEIGHTS_SHA256 = "dd79e50cad8858c1593efab8b301a538059d68e3b70dd8768ade2f790ae6ac9b"
CHECKSUMS_SHA256 = "8120abfe2624d9399dfed691ea556ed94fba6ece4f19f4d2122a433e6d94bc61"
BASAL_COMMIT = "50ce7997520b336e214d6f916aa3e0e4ed83cdc7"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_snapshot(model: Path, *, full: bool = True) -> None:
    """Check the snapshot against the pinned `SHA256SUMS` (and, with `full`, every listed file).

    `prepared/` entries are torch-inductor caches for basal's compiled mode; the eager BF16 path
    never reads them and the snapshot may omit them, so they are skipped (as in the sibling
    project's verified B0 run).
    """
    manifest = model / "SHA256SUMS"
    if _sha256(manifest) != CHECKSUMS_SHA256:
        raise ValueError(f"{manifest} is not the pinned checksum manifest")
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        if name == "model.safetensors" and expected != WEIGHTS_SHA256:
            raise ValueError("the manifest does not pin the expected weights")
        if full and not name.startswith("prepared/") and _sha256(model / name) != expected:
            raise ValueError(f"{model / name} does not match the pinned snapshot")


def verify_derived_snapshot(model: Path, manifest_sha256: str) -> None:
    """Check a snapshot this project wrote (e.g. the S1 LoRA merge) against its own `SHA256SUMS`,
    whose hash was recorded when it was written, and every file the manifest lists."""
    manifest = model / "SHA256SUMS"
    if _sha256(manifest) != manifest_sha256:
        raise ValueError(f"{manifest} is not the manifest recorded for this snapshot")
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        if _sha256(model / name) != expected:
            raise ValueError(f"{model / name} does not match its manifest")


def load_server(model: Path, *, device: str = "cuda") -> Any:
    """The pinned eager BF16 engine with media on and one option order (the B0 reference flags)."""
    flags = server.parser().parse_args(
        [
            "--model",
            str(model),
            "--mode",
            "eager",
            "--eager-forward",
            "basal",
            "--media",
            "on",
            "--orders",
            "1",
            "--dtype",
            "bfloat16",
            "--device",
            device,
            "--host",
            "127.0.0.1",
        ]
    )
    return server.Server(flags)


def request_body(
    state: str, instructions: str, options: Sequence[str], png: bytes
) -> dict[str, Any]:
    """A one-question `choice` request with one image, in the basal HTTP request format."""
    return {
        "state": state,
        "questions": {
            "decision": {"type": "choice", "instructions": instructions, "criteria": list(options)}
        },
        "media": [{"type": "image", "data": base64.b64encode(png).decode("ascii")}],
        "detail": "default",
        "lang": "en",
    }


@dataclass
class _Capture:
    logits: list[tuple[float, ...]]
    option_ids: list[tuple[int, ...]]


@contextmanager
def _capture(srv: Any) -> Iterator[_Capture]:
    result = _Capture([], [])
    original_logits = CodeReadout.logits
    original_media = srv.backend.run_media

    def logits(readout: Any, hidden: Any, rows: Any) -> Any:
        scores = original_logits(readout, hidden, rows)
        if scores.ndim != 1:
            raise RuntimeError("expected one eager readout")
        result.logits.append(tuple(scores.detach().float().cpu().tolist()))
        return scores

    def media(messages: Any, ids: Sequence[Sequence[int]], *args: Any) -> Any:
        result.option_ids.extend(tuple(row) for row in ids)
        return original_media(messages, ids, *args)

    with (
        patch.object(CodeReadout, "logits", logits),
        patch.object(srv.backend, "run_media", media),
    ):
        yield result


def prepare(srv: Any, body: dict[str, Any]) -> tuple[Any, Any, Any, Any, int]:
    (question,) = server.to_items(
        body["state"], body["questions"], srv.max_options, force_lang="en"
    )
    (branch,) = srv.branches_of([question])
    (perm,) = branch[2]
    if list(perm) != list(range(len(question["options"]))):
        raise RuntimeError("the reference requires canonical option order")
    media = srv.media_of(body, None)
    instruction, options = question["branches"][0]
    messages = media_messages(
        question["state"], instruction, options, media["kinds"], "en", srv.fmt, srv.tok
    )
    return messages, branch[4], media, question["type"], len(options)


@dataclass(frozen=True)
class Scored:
    option_logits: tuple[float, ...]
    option_token_ids: tuple[int, ...]
    stock_probabilities: tuple[float, ...]
    stock_temperature: float


def score(srv: Any, body: dict[str, Any]) -> Scored:
    """One forward: raw option-code logits, their token IDs and stock-calibrated probabilities."""
    with _capture(srv) as captured:
        messages, ids, media, kind, count = prepare(srv, body)
        limit = getattr(srv, "context", None)
        ((probs, _, _),) = srv.backend.run_media(
            [messages],
            ids,
            media["images"],
            media["audio"],
            media["max_soft_tokens"],
            limit[0] if limit else None,
        )
        temperature = float(server.temperature(srv.cal, kind, count))
        calibrated = server.temper(torch.tensor(probs), temperature)
    (logits,) = captured.logits
    (option_ids,) = captured.option_ids
    if len(logits) != count:
        raise RuntimeError("option logit count differs from the option count")
    return Scored(
        tuple(logits), tuple(option_ids), tuple(float(x) for x in calibrated.tolist()), temperature
    )
