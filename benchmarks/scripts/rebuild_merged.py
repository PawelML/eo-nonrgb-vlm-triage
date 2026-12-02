"""S2 phase 2: rebuild the merged S1 snapshot on another machine and compare it with the original.

Loads the pinned public base snapshot (verified against its pinned checksums), attaches the S1
adapter, merges it with the same fp32 code as `merge_lora.py` and exports it the same way. Every
file is then compared with the hashes the S1 merge report recorded; per-tensor SHA-256 digests of
the weights are written too, so a mismatch can be located tensor by tensor against the original
(`--tensor-digests` on the original snapshot). No split is read.

    python benchmarks/scripts/rebuild_merged.py --model <base snapshot> \
        --adapter <run>/best_adapter --run-json <run>/run.json --out <merged dir> \
        --platform colab_l4_sm89 --report merged_rebuild.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, portable, sha256_file

MERGE_REPORT = Path("artifacts/s1/merge_parity.json")


def tensor_digests(weights: Path) -> dict[str, str]:
    """SHA-256 of every tensor's raw bytes in a safetensors file, by tensor name."""
    from safetensors import safe_open

    out = {}
    with safe_open(str(weights), framework="pt") as handle:
        for name in sorted(handle.keys()):
            tensor = handle.get_tensor(name).contiguous()
            raw = tensor.view(-1).view(dtype=__import__("torch").uint8).numpy().tobytes()
            out[name] = hashlib.sha256(raw).hexdigest()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="pinned base snapshot")
    parser.add_argument("--adapter", type=Path, help="S1 best_adapter folder")
    parser.add_argument("--run-json", type=Path, help="S1 run record (for basal.json)")
    parser.add_argument("--out", type=Path, help="merged snapshot directory to write")
    parser.add_argument("--platform", default="colab_l4_sm89")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--tensor-digests", type=Path, help="only write per-tensor digests of this snapshot"
    )
    args = parser.parse_args()
    if args.tensor_digests:
        digests = tensor_digests(args.tensor_digests / "model.safetensors")
        args.report.write_text(json.dumps(digests, indent=1) + "\n", encoding="utf-8")
        return

    import torch
    from peft import PeftModel

    from eo_triage.vlm import basal_runner, lora
    from eo_triage.vlm.tiles import runtime_versions

    require_platform(args.platform)
    basal_runner.verify_snapshot(args.model, full=True)
    expected = json.loads(MERGE_REPORT.read_text(encoding="utf-8"))
    adapter_file = args.adapter / "adapter_model.safetensors"
    if sha256_file(adapter_file) != expected["adapter_sha256"]:
        raise ValueError("the adapter is not the one the S1 merge report recorded")
    run: dict[str, Any] = json.loads(args.run_json.read_text(encoding="utf-8"))
    srv = basal_runner.load_server(args.model)
    base = srv.backend.model
    peft_model = PeftModel.from_pretrained(base, str(args.adapter))
    merged = lora.merge_fp32(peft_model)
    if merged is not base:
        raise RuntimeError("the merge returned another model object than the served one")
    sums = lora.save_snapshot(merged, args.model, args.out, finetuned=lora.finetuned_record(run))
    original = expected["snapshot"]["files"]
    report = {
        "gate": "S2",
        "check": "merged_snapshot_rebuild",
        "platform": args.platform,
        "versions": runtime_versions(("transformers", "basal", "peft", "safetensors")),
        "adapter_sha256": expected["adapter_sha256"],
        "merge_report_sha256": sha256_file(MERGE_REPORT),
        "snapshot": {
            "path": portable(str(args.out)),
            "sha256sums_sha256": sha256_file(args.out / "SHA256SUMS"),
            "files": sums,
        },
        "run_dir": expected["run_dir"],
        "original_files": original,
        "original_sha256sums_sha256": expected["snapshot"]["sha256sums_sha256"],
        "identical_files": sorted(n for n in sums if original.get(n) == sums[n]),
        "different_files": sorted(n for n in sums if original.get(n) != sums[n]),
        "identical": sums == original,
        "tensor_digests": tensor_digests(args.out / "model.safetensors"),
        "torch_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "command": command_line(),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("identical", "different_files")}, indent=1))


if __name__ == "__main__":
    main()
