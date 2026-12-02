"""S4: assemble the board's option logits into an S3 row folder, without parsing them.

Takes the `run_jetson.py` collection records for `cal_fit` and `val_eval` (committed under
`artifacts/s4/`) and the score archives copied back from the board. Each archive must hash to its
record; it is then copied byte for byte to `<out>/<split>_logits.npz`, and `run_meta.json` is
written in the layout `fit_s3.py` reads (row, platform, lockfile hash, per-split logits hash).
Nothing is loaded from either archive here, so the `val_eval` scores stay unread until the frozen
Jetson fit is committed. Both collections must be full splits from the same engines, inputs and
power mode.

    uv run python benchmarks/scripts/collect_jetson_row.py \
        --collection artifacts/s4/jetson_cal_fit.json artifacts/s4/jetson_val_eval.json \
        --scores-dir /data/eo-nonrgb-vlm-triage/build/s4/board
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from eo_triage.provenance import command_line, git_commit, portable, read_committed, sha256_file

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
INPUTS = Path("artifacts/s4/jetson_inputs.json")
ENGINES = Path("artifacts/s4/jetson_engines.json")
OUT = Path("/data/eo-nonrgb-vlm-triage/build/s4/jetson_w4a16")
SPLITS = ("cal_fit", "val_eval")


def same_run(records: dict[str, dict[str, Any]]) -> None:
    """Both collections come from the same engines, power mode and runtime, at full splits."""
    inputs = json.loads(INPUTS.read_text(encoding="utf-8"))["splits"]
    # Both records key files by engine-relative path; the build record also includes sizes.
    engine_files = json.loads(read_committed(ENGINES))["files"]
    expected_hashes = {name: entry["sha256"] for name, entry in engine_files.items()}
    for split, record in records.items():
        if record["split"] != split or record["platform"] != "jetson_edge_verified":
            raise ValueError(f"{split}: not a board collection for this split")
        if record["smoke_limit"] is not None or record["samples"] != inputs[split]["decisions"]:
            raise ValueError(f"{split}: not a full-split collection")
        if record["input_manifest_sha256"] != inputs[split]["manifest_sha256"]:
            raise ValueError(f"{split}: inputs differ from {INPUTS}")
        if record["engine_row"] != "jetson_w4a16":
            raise ValueError(f"{split}: engine_row must be jetson_w4a16")
        if record["engines"] != expected_hashes:
            raise ValueError(f"{split}: engine hashes differ from {ENGINES}")
    first, second = (records[s] for s in SPLITS)
    for key in ("batch_size", "power", "dataset"):
        if first[key] != second[key]:
            raise ValueError(f"the two collections differ in {key}")
    if (
        first["software"]["runtime_binaries_sha256"]
        != second["software"]["runtime_binaries_sha256"]
    ):
        raise ValueError("the two collections ran different runtime binaries")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", nargs=2, required=True, type=Path, help="cal_fit, val_eval")
    parser.add_argument("--scores-dir", required=True, type=Path, help="archives copied back")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    records = {
        split: json.loads(path.read_text(encoding="utf-8"))
        for split, path in zip(SPLITS, args.collection, strict=True)
    }
    same_run(records)
    lock_sha = sha256_file(LOCK)
    if records["cal_fit"]["dataset"]["lock_sha256"] != lock_sha:
        raise ValueError("the board inputs were frozen for another lockfile")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; the row folder is written once")
    args.out.mkdir(parents=True)
    splits: dict[str, Any] = {}
    for split, path in zip(SPLITS, args.collection, strict=True):
        record = records[split]
        source = args.scores_dir / Path(record["option_logprobs"]["path"]).name
        digest = sha256_file(source)
        if digest != record["option_logprobs"]["sha256"]:
            raise ValueError(f"{source} does not match its collection record")
        target = args.out / f"{split}_logits.npz"
        shutil.copyfile(source, target)
        if sha256_file(target) != digest:
            raise RuntimeError(f"copy of {source} changed its bytes")
        splits[split] = {
            "logits_sha256": digest,
            "decisions": record["samples"],
            "collection_record": str(path),
            "collection_record_sha256": sha256_file(path),
        }
    first = records["cal_fit"]
    meta = {
        "row": first["engine_row"],
        "platform": "jetson_edge_verified",
        "assembled_on": "rtx3090_server",
        "assembled_git_commit": git_commit(Path(".")),
        "assembled_command": command_line(),
        "git_commit": first["git_commit"],
        "lock_sha256": lock_sha,
        "power": first["power"],
        "hardware": first["hardware"],
        "served_checkpoint": first["served_checkpoint"],
        "readout": first["readout"],
        "labels": "not in the archives; taken from the lockfile by sample ID when scored",
        "source_dir": portable(str(args.scores_dir)),
        "splits": splits,
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"row": meta["row"], "splits": splits}, indent=1))


if __name__ == "__main__":
    main()
