"""Gate S1: merge a LoRA adapter into basal-omni-1.0-mini in fp32, export a basal snapshot, and
check logit parity (Rule 2) on internal-holdout tiles of `train_adapt` (cal_fit / val_eval are
never opened).

Parity rows (option-code logits, same probe tiles):
- adapter-attached vs. merged, transformers forward (the merge itself);
- merged transformers forward vs. merged served path (basal eager engine, the scored path);
- merged served path in memory vs. the exported snapshot reloaded from disk (export is lossless).

    uv run --extra server python benchmarks/scripts/merge_lora.py --model <base snapshot> \
        --root <root>/eo-triage-v1 --run-dir /data/eo-nonrgb-vlm-triage/build/s1/runs/<run> \
        --out /data/eo-nonrgb-vlm-triage/models/<name>
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel

from eo_triage.baseline.data import internal_holdout, load_records, load_tile
from eo_triage.data import sar
from eo_triage.eval.parity import logit_parity
from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable, sha256_file
from eo_triage.vlm import basal_runner, lora, prompt

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")


def body_for(linear: np.ndarray[Any, Any]) -> dict[str, Any]:
    png = sar.png_bytes(sar.false_color(linear))
    return basal_runner.request_body(prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, png)


def hf_logits(srv: Any, model: Any, encoded: list[Any]) -> np.ndarray[Any, Any]:
    out = []
    with torch.no_grad():
        for inputs, ids in encoded:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(lora.option_logits(srv, model, inputs, ids).float().cpu().numpy())
    return np.asarray(out, dtype=np.float64)


def served_logits(srv: Any, bodies: list[dict[str, Any]]) -> np.ndarray[Any, Any]:
    with torch.no_grad():
        return np.asarray(
            [basal_runner.score(srv, body).option_logits for body in bodies], dtype=np.float64
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="base snapshot")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="merged snapshot directory")
    parser.add_argument("--probes", type=int, default=64)
    parser.add_argument("--report", type=Path, default=Path("artifacts/s1/merge_parity.json"))
    args = parser.parse_args()

    commit = git_commit(Path("."))
    require_platform("rtx3090_server")
    basal_runner.verify_snapshot(args.model, full=True)
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if (
        sha256_file(args.root / "train_adapt.jsonl")
        != lock["splits"]["train_adapt"]["records_sha256"]
    ):
        raise ValueError("train_adapt records do not match the lockfile")
    run = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    _, holdout = internal_holdout(load_records(args.root, "train_adapt"), fraction=0.15)
    probes = holdout[:: max(1, len(holdout) // args.probes)][: args.probes]
    bodies = [body_for(load_tile(args.root, r)) for r in probes]

    srv = basal_runner.load_server(args.model)
    base = srv.backend.model
    encoded = [lora.encode(srv, body) for body in bodies]
    peft_model = PeftModel.from_pretrained(base, str(args.run_dir / "best_adapter"))
    peft_model.eval()
    attached = hf_logits(srv, peft_model, encoded)
    merged = lora.merge_fp32(peft_model)
    if merged is not base:
        raise RuntimeError("the merge returned another model object than the served one")
    merged_hf = hf_logits(srv, merged, encoded)
    merged_served = served_logits(srv, bodies)

    sums = lora.save_snapshot(
        merged,
        args.model,
        args.out,
        finetuned={
            "base": f"{basal_runner.MODEL_ID}@{basal_runner.MODEL_REVISION}",
            "method": (
                f"LoRA rank {run['config']['rank']} alpha {run['config']['alpha']}, scope "
                f"{run['config']['scope']}, merged in fp32 (eo-nonrgb-vlm-triage S1)"
            ),
            "train_split": "eo-triage-v1 train_adapt (fit part)",
            "run": run["run_name"],
            "best_step": run["best"]["step"],
        },
    )
    del srv, base, merged, peft_model
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = basal_runner.load_server(args.out)
    reloaded_served = served_logits(reloaded, bodies)

    report = {
        "gate": "S1",
        "check": "lora_merge_and_export_parity",
        "platform": "rtx3090_server",
        "status": "measured",
        "splits_read": ["train_adapt"],
        "probe_tiles": len(probes),
        "probe_source": "internal holdout of train_adapt, evenly spaced",
        "run_dir": portable(str(args.run_dir)),
        "run_json_sha256": sha256_file(args.run_dir / "run.json"),
        "adapter_sha256": sha256_file(args.run_dir / "best_adapter" / "adapter_model.safetensors"),
        "merge": "fp32: W + scale * B @ A, one rounding to bf16",
        "snapshot": {
            "path": portable(str(args.out)),
            "sha256sums_sha256": sha256_file(args.out / "SHA256SUMS"),
            "files": sums,
        },
        "parity": {
            "adapter_vs_merged_hf_forward": logit_parity(attached, merged_hf),
            "merged_hf_forward_vs_merged_served": logit_parity(merged_hf, merged_served),
            "merged_served_vs_reloaded_snapshot_served": logit_parity(
                merged_served, reloaded_served
            ),
        },
        "versions": {
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "peft": __import__("peft").__version__,
            "transformers": __import__("transformers").__version__,
        },
        "lock_sha256": sha256_file(args.lock),
        "git_commit": commit,
        "command": command_line(),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["parity"], indent=1))


if __name__ == "__main__":
    main()
