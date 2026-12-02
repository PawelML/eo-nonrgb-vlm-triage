# Copied from basal-omni-inference-opt benchmarks/scripts/prepare_jetson_inputs.py (commit e292235), Apache-2.0; adapted for S4.  # noqa: E501
"""S4: freeze the exact model inputs of every tile for the Jetson runner.

Each tile goes through the eager server's own request path (`basal_runner.prepare` and
`run_media`, the S1/S2 path: basal's `media_messages`, the chat template, the answer prefill and
the processor at the request's `max_soft_tokens`). The processor call is captured and the run is
stopped there, before any forward pass, so no scores are computed. For every tile this script
stores:

- the rendered prompt, split at its single image placeholder;
- the processor's resized image, reassembled from its patches as uint8 RGB. It is checked by
  re-patchifying it with the processor's own image processor (no resize), which must reproduce
  `pixel_values` and `image_position_ids` exactly;
- the processor's `input_ids` (reference for the runtime's tokenization) and the option IDs,
  which must be the first three codes of the committed vocabulary map.

The Jetson runner feeds the image with `do_resize: false`, so both platforms see the same
pixels. Labels are not written. Outputs go to a local directory outside git. Requires the
`server` extra and a CUDA GPU (the server loads the model, but no tile is scored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable
from eo_triage.provenance import sha256_file as sha256
from eo_triage.vlm import basal_runner, prompt
from eo_triage.vlm.tiles import load_split, tile_png

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
MERGE = Path("artifacts/s1/merge_parity.json")
VOCAB = Path("artifacts/s4/vocab_map.json")
PLACEHOLDER = "<|image|>"
SPLITS = ("cal_fit", "val_eval")


class _Stop(Exception):
    """Raised inside the processor call once its inputs and outputs are captured."""


def reassemble(pixel_values: torch.Tensor, positions: torch.Tensor, patch_size: int) -> np.ndarray:
    """Processor patches [max_patches, patch*patch*3] → uint8 image [H, W, 3]."""
    valid = (positions >= 0).all(-1)
    count = int(valid.sum())
    if not bool(valid[:count].all()):
        raise RuntimeError("padding patches are not all at the end")
    grid = positions[:count]
    cols, rows = int(grid[:, 0].max()) + 1, int(grid[:, 1].max()) + 1
    if cols * rows != count:
        raise RuntimeError("patch grid is not a full rectangle")
    scaled = pixel_values[:count].double() * 255.0
    values = scaled.round()
    if float((scaled - values).abs().max()) > 1e-3:
        raise RuntimeError("pixel values are not uint8 levels")
    image = (
        values.to(torch.uint8).reshape(rows, cols, patch_size, patch_size, 3).permute(0, 2, 1, 3, 4)
    )
    result: np.ndarray = image.reshape(rows * patch_size, cols * patch_size, 3).numpy()
    return result


@contextmanager
def _captured(srv: Any) -> Iterator[list[tuple[dict[str, Any], dict[str, torch.Tensor], Any]]]:
    """Capture (processor keywords, processor tensors, option ids) and stop before the forward."""
    processor = type(srv.backend.proc)
    original_call = processor.__call__
    original_media = srv.backend.run_media
    seen: list[tuple[dict[str, Any], dict[str, torch.Tensor], Any]] = []
    pending: list[Any] = []

    def call(self: Any, *positional: Any, **keyword: Any) -> Any:
        encoding = original_call(self, *positional, **keyword)
        tensors = {k: v.detach().cpu() for k, v in encoding.items() if torch.is_tensor(v)}
        seen.append((keyword, tensors, pending.pop()))
        raise _Stop

    def media(messages: Any, ids: Any, *rest: Any) -> Any:
        pending.append([list(map(int, row)) for row in ids])
        return original_media(messages, ids, *rest)

    with (
        patch.object(processor, "__call__", call),
        patch.object(srv.backend, "run_media", media),
    ):
        yield seen


def capture_one(srv: Any, body: dict[str, Any], seen: list[Any]) -> tuple[Any, Any, Any]:
    seen.clear()
    messages, ids, media, _, _ = basal_runner.prepare(srv, body)
    limit = getattr(srv, "context", None)
    try:
        srv.backend.run_media(
            [messages],
            ids,
            media["images"],
            media["audio"],
            media["max_soft_tokens"],
            limit[0] if limit else None,
        )
    except _Stop:
        pass
    if len(seen) != 1:
        raise RuntimeError("expected exactly one processor call, stopped before the forward")
    result: tuple[Any, Any, Any] = seen[0]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="S1 merged snapshot")
    parser.add_argument("--root", required=True, type=Path, help="frozen dataset root")
    parser.add_argument("--output", required=True, type=Path, help="local directory")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--limit", type=int, help="first N tiles per split (smoke test)")
    parser.add_argument("--artifact", type=Path, help="manifest JSON to write")
    args = parser.parse_args()
    require_platform("rtx3090_server")
    merge = json.loads(MERGE.read_text(encoding="utf-8"))
    basal_runner.verify_derived_snapshot(args.model, merge["snapshot"]["sha256sums_sha256"])
    codes = json.loads(VOCAB.read_text(encoding="utf-8"))["code_token_ids"]
    expected_ids = list(codes[: len(prompt.OPTIONS)])
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    srv = basal_runner.load_server(args.model)
    images_proc = srv.backend.proc.image_processor
    patch_size = int(images_proc.patch_size)

    if args.output.exists():
        raise RuntimeError(f"{args.output} exists; choose a new output directory")
    image_dir = args.output / "images"
    image_dir.mkdir(parents=True)
    summary: dict[str, Any] = {}
    with _captured(srv) as seen:
        for name in args.splits:
            rows = load_split(args.root, lock, name)[: args.limit]
            records, token_rows = [], []
            for row in rows:
                body = basal_runner.request_body(
                    prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, tile_png(args.root, row)
                )
                keyword, enc, option_ids = capture_one(srv, body, seen)
                if option_ids != [expected_ids]:
                    raise RuntimeError(f"{row['sample_id']}: option IDs are not the first codes")
                (text,) = keyword["text"]
                (soft,) = {keyword["images_kwargs"]["max_soft_tokens"]}
                if text.count(PLACEHOLDER) != 1:
                    raise RuntimeError(f"{row['sample_id']}: expected one image placeholder")
                before, after = text.split(PLACEHOLDER)
                pixels, positions = enc["pixel_values"][0], enc["image_position_ids"][0]
                image = reassemble(pixels, positions, patch_size)
                again = images_proc(
                    images=[Image.fromarray(image)],
                    do_resize=False,
                    max_soft_tokens=soft,
                    return_tensors="pt",
                )
                if not (
                    torch.equal(again["pixel_values"][0], pixels)
                    and torch.equal(again["image_position_ids"][0], positions)
                ):
                    raise RuntimeError(
                        f"{row['sample_id']}: the reassembled image does not round-trip"
                    )
                file = image_dir / f"{row['sample_id']}.png"
                Image.fromarray(image).save(file)
                ids = enc["input_ids"][0].to(torch.int32).numpy()
                token_rows.append(ids)
                records.append(
                    {
                        "sample_id": row["sample_id"],
                        "n_options": len(expected_ids),
                        "option_token_ids": expected_ids,
                        "text_before_image": before,
                        "text_after_image": after,
                        "image": f"images/{file.name}",
                        "image_sha256": sha256(file),
                        "image_height": int(image.shape[0]),
                        "image_width": int(image.shape[1]),
                        "max_soft_tokens": int(soft),
                        "input_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                        "input_tokens": int(ids.size),
                    }
                )
            manifest = args.output / f"{name}.jsonl"
            manifest.write_text("".join(json.dumps(r) + "\n" for r in records))
            offsets = np.cumsum([0] + [len(t) for t in token_rows])
            np.savez(
                args.output / f"{name}_input_ids.npz",
                sample_ids=np.array([r["sample_id"] for r in records]),
                offsets=offsets,
                input_ids=np.concatenate(token_rows),
            )
            summary[name] = {
                "decisions": len(records),
                "manifest_sha256": sha256(manifest),
                "input_ids_sha256": sha256(args.output / f"{name}_input_ids.npz"),
                "images_sha256": hashlib.sha256(
                    "".join(r["image_sha256"] for r in records).encode()
                ).hexdigest(),
                "image_sizes": sorted(
                    {(r["image_height"], r["image_width"]) for r in records}, key=str
                ),
                "input_tokens_max": max(r["input_tokens"] for r in records),
                "max_soft_tokens": sorted({r["max_soft_tokens"] for r in records}),
            }
            print(name, json.dumps(summary[name]), flush=True)
    if args.artifact is not None:
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "gate": "S4",
            "work_item": "frozen Jetson inputs (exact processor contract, no forward pass)",
            "platform": "rtx3090_server",
            "git_commit": git_commit(Path(".")),
            "command": command_line(),
            "model": {
                "snapshot": portable(str(args.model)),
                "merge_report": str(MERGE),
                "sha256sums_sha256": merge["snapshot"]["sha256sums_sha256"],
                "note": "tokenizer and processor are identical in the S2 W4A16 checkpoint",
            },
            "dataset": {"lock": str(LOCK), "lock_sha256": sha256(LOCK)},
            "prompt_version": prompt.PROMPT_VERSION,
            "vocab_record": str(VOCAB),
            "labels_written": False,
            "output": portable(str(args.output)),
            "smoke_limit": args.limit,
            "patch_size": patch_size,
            "splits": summary,
        }
        args.artifact.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
