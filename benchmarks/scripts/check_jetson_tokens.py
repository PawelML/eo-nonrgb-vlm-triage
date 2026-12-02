# Copied from basal-omni-inference-opt benchmarks/scripts/check_jetson_tokens.py (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4.  # noqa: E501
"""S4: check that the runtime tokenizes every frozen prompt exactly like the reference processor.

Encodes each decision's prompt (text before the image, `<|image|>`, text after) with
TensorRT-Edge-LLM's own tokenizer (`benchmarks/jetson/encode_prompts.cpp`), applies the runtime's
image expansion (`Gemma4ViTRunner::textPreprocess`: begin-of-image, one image token per soft
token, end-of-image) and requires the result to equal the processor's `input_ids` frozen with the
inputs. Covers every `cal_fit` and `val_eval` decision. Runs on the Jetson (Python 3.10, numpy).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eo_triage.edge.board import INPUTS_RECORD, TENSORRT_EDGELLM, board, require_jetson, run
from eo_triage.provenance import command_line, sha256_file

IMAGE, BEGIN, END = 258880, 255999, 258882
PLACEHOLDER = "<|image|>"


def expand(ids: list[int], soft_tokens: int) -> list[int]:
    """The runtime's expansion of each image placeholder (it adds the markers when absent)."""
    out: list[int] = []
    for k, token in enumerate(ids):
        if token != IMAGE:
            out.append(token)
            continue
        if not (k > 0 and ids[k - 1] == BEGIN):
            out.append(BEGIN)
        out.extend([IMAGE] * soft_tokens)
        if not (k + 1 < len(ids) and ids[k + 1] == END):
            out.append(END)
    return out


def check_split(
    inputs: Path, split: str, record: dict[str, Any], encoder: Path, tokenizer: Path
) -> dict[str, Any]:
    manifest = inputs / f"{split}.jsonl"
    archive = inputs / f"{split}_input_ids.npz"
    if sha256_file(manifest) != record["manifest_sha256"]:
        raise RuntimeError(f"{manifest} does not match its committed record")
    if sha256_file(archive) != record["input_ids_sha256"]:
        raise RuntimeError(f"{archive} does not match its committed record")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    with np.load(archive, allow_pickle=False) as data:
        if data["sample_ids"].tolist() != [r["sample_id"] for r in rows]:
            raise RuntimeError(f"{archive} is not in manifest order")
        offsets, flat = data["offsets"], data["input_ids"]
    prompts = "\0".join(r["text_before_image"] + PLACEHOLDER + r["text_after_image"] for r in rows)
    result = subprocess.run(
        [str(encoder), str(tokenizer)],
        input=prompts + "\0",
        capture_output=True,
        text=True,
        check=True,
    )
    # The runtime's logger also writes to stdout ("[hh:mm:ss.mmm] [INFO] ..."); ID lines are digits.
    lines = [line for line in result.stdout.splitlines() if not line.startswith("[")]
    if len(lines) != len(rows):
        raise RuntimeError(f"encoder returned {len(lines)} lines for {len(rows)} prompts")
    mismatches = []
    for i, (row, line) in enumerate(zip(rows, lines, strict=True)):
        reference = flat[offsets[i] : offsets[i + 1]].tolist()
        soft = reference.count(IMAGE)
        runtime = expand([int(t) for t in line.split()], soft)
        if runtime != reference:
            first = next(
                (k for k, (a, b) in enumerate(zip(runtime, reference, strict=False)) if a != b),
                min(len(runtime), len(reference)),
            )
            mismatches.append(
                {
                    "sample_id": row["sample_id"],
                    "reference_tokens": len(reference),
                    "runtime_tokens": len(runtime),
                    "first_difference": first,
                    "reference_window": reference[max(0, first - 2) : first + 3],
                    "runtime_window": runtime[max(0, first - 2) : first + 3],
                }
            )
    return {
        "decisions": len(rows),
        "exact_matches": len(rows) - len(mismatches),
        "mismatches": mismatches[:20],
        "mismatch_count": len(mismatches),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="frozen inputs directory")
    parser.add_argument("--encoder", required=True, type=Path, help="built encode_prompts")
    parser.add_argument("--tokenizer", required=True, type=Path, help="engine llm/ directory")
    parser.add_argument("--splits", nargs="+", default=["cal_fit", "val_eval"])
    parser.add_argument("--artifact", required=True, type=Path)
    args = parser.parse_args()
    require_jetson()
    frozen = json.loads(INPUTS_RECORD.read_text())["splits"]
    splits = {
        name: check_split(args.inputs, name, frozen[name], args.encoder, args.tokenizer)
        for name in args.splits
    }
    record = {
        "schema_version": "1.0",
        "gate": "S4",
        "platform": "jetson_edge_verified",
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "hardware": board(),
        "software": {
            "python": sys.version.split()[0],
            "tensorrt_edgellm": TENSORRT_EDGELLM,
            "encoder_sha256": sha256_file(args.encoder),
        },
        "tokenizer_files": {
            p.name: sha256_file(p)
            for p in sorted(args.tokenizer.glob("tokenizer*.json"))
            if p.is_file()
        },
        "inputs_record": str(INPUTS_RECORD),
        "splits": splits,
        "all_exact": all(s["mismatch_count"] == 0 for s in splits.values()),
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: (v["exact_matches"], v["decisions"]) for k, v in splits.items()}))
    if not record["all_exact"]:
        raise SystemExit("tokenization differs from the reference")


if __name__ == "__main__":
    main()
