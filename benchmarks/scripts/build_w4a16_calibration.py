"""S2 phase 1: W4A16 quantizer calibration inputs, from `cal_fit` only.

Splits `cal_fit` once (seeded, stratified by label; `eo_triage.quant.calibration`) into 256
calibration tiles and 738 check tiles. The 256 tiles' model inputs are captured from the pinned
eager server's own processor call during a real forward of the merged S1 model, so the quantizer
sees exactly the prompt, image tokens and pixel values that serving uses. They are saved outside the
repository; the committed manifest records both ID lists and the inputs' SHA-256. `val_eval` and
`train_adapt` are not read.

Approach adapted from basal-omni-inference-opt benchmarks/scripts/build_w4a16_calibration.py
(commit e292235), Apache-2.0.

    uv run --extra server python benchmarks/scripts/build_w4a16_calibration.py \
        --model /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1 \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable, sha256_file
from eo_triage.quant import calibration
from eo_triage.vlm import basal_runner, prompt, tiles

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
MERGE_REPORT = Path("artifacts/s1/merge_parity.json")
MANIFEST = Path("artifacts/s2/w4a16_calibration.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="merged S1 snapshot")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/data/eo-nonrgb-vlm-triage/build/s2/w4a16_calibration_inputs.pt"),
    )
    args = parser.parse_args()
    commit = git_commit(Path("."))
    require_platform("rtx3090_server")
    merge = json.loads(MERGE_REPORT.read_text(encoding="utf-8"))
    basal_runner.verify_derived_snapshot(args.model, merge["snapshot"]["sha256sums_sha256"])
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    records = tiles.load_split(args.root, lock, "cal_fit")
    chosen, check = calibration.split_cal_fit(records)

    srv = basal_runner.load_server(args.model)
    processor = type(srv.backend.proc)
    original = processor.__call__
    captured: list[dict[str, torch.Tensor]] = []

    def capture(proc: Any, *positional: Any, **keyword: Any) -> Any:
        encoding = original(proc, *positional, **keyword)
        captured.append(
            {k: v.detach().cpu().clone() for k, v in encoding.items() if torch.is_tensor(v)}
        )
        return encoding

    inputs = []
    with patch.object(processor, "__call__", capture):
        for record in chosen:
            captured.clear()
            png = tiles.tile_png(args.root, record)
            body = basal_runner.request_body(prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, png)
            basal_runner.score(srv, body)
            if len(captured) != 1:
                raise RuntimeError(f"expected one processor call for {record['sample_id']}")
            inputs.append(captured[0])
    if args.output.exists():
        raise RuntimeError(f"{args.output} exists; refusing to overwrite calibration inputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ids = [r["sample_id"] for r in chosen]
    torch.save({"sample_ids": ids, "inputs": inputs}, args.output)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "gate": "S2",
        "work_item": "W4A16 quantizer calibration inputs",
        "platform": "rtx3090_server",
        "git_commit": commit,
        "command": command_line(),
        "lock_sha256": sha256_file(LOCK),
        "model": {
            "path": portable(str(args.model)),
            "snapshot_sha256sums_sha256": merge["snapshot"]["sha256sums_sha256"],
            "merge_report_sha256": sha256_file(MERGE_REPORT),
        },
        "source_split": "cal_fit",
        "seed": calibration.SEED,
        "stratified_by": "label",
        "calibration_label_counts": dict(sorted(Counter(r["label"] for r in chosen).items())),
        "check_label_counts": dict(sorted(Counter(r["label"] for r in check).items())),
        "calibration_sample_ids": ids,
        "check_sample_ids": [r["sample_id"] for r in check],
        "input_keys": sorted(inputs[0]),
        "input_tokens_total": sum(int(x["input_ids"].numel()) for x in inputs),
        "inputs_file": portable(str(args.output)),
        "inputs_file_sha256": sha256_file(args.output),
    }
    MANIFEST.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print({k: v for k, v in record.items() if not k.endswith("sample_ids")})


if __name__ == "__main__":
    main()
