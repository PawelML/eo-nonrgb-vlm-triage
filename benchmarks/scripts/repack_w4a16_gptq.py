# Copied from basal-omni-inference-opt benchmarks/scripts/repack_w4a16_gptq.py (commit e292235), Apache-2.0; adapted for S4.  # noqa: E501
"""Repack the S2 W4A16 GPTQ checkpoint (compressed-tensors) into the AutoGPTQ layout.

TensorRT-Edge-LLM 0.10.0 loads INT4 GPTQ checkpoints only in the AutoGPTQ layout
(``quant_method: gptq``). The conversion is lossless: every layer's codes are checked
against compressed-tensors' own unpacking and Edge-LLM's own GPTQ unpacking, and every
scale must survive BF16 → FP16 exactly. No data is read; the S2 weights (fitted on
``cal_fit`` only) are reused unchanged. The copied snapshot files get a fresh ``SHA256SUMS``.

Run in the Edge-LLM export environment with ``PYTHONPATH=src``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit
from eo_triage.provenance import sha256_file as sha256
from eo_triage.quant.config_compat import to_global_head_dim
from eo_triage.quant.gptq_layout import gptq_zeros, pack_gptq, unpack_compressed

BUILD = Path("artifacts/s2/w4a16_build.json")
SUFFIXES = (".weight_packed", ".weight_scale", ".weight_shape")


def convert(
    source: Any, prefix: str, group: int, unpack_ct: Any, unpack_edge: Any
) -> dict[str, torch.Tensor]:
    out_features, in_features = (int(v) for v in source.get_tensor(prefix + ".weight_shape"))
    packed = source.get_tensor(prefix + ".weight_packed")
    scale = source.get_tensor(prefix + ".weight_scale")
    if scale.shape != (out_features, in_features // group):
        raise RuntimeError(f"{prefix}: unexpected scale shape {tuple(scale.shape)}")
    codes = unpack_compressed(packed.numpy(), in_features)
    library = unpack_ct(packed, 4, torch.Size([out_features, in_features])).numpy()
    if not np.array_equal(codes, library.astype(np.int8)):
        raise RuntimeError(f"{prefix}: codes differ from compressed-tensors' unpacking")
    qweight = torch.from_numpy(pack_gptq(codes))
    edge = unpack_edge(qweight).numpy().astype(np.int16) - 8
    if not np.array_equal(edge.T, codes):
        raise RuntimeError(f"{prefix}: Edge-LLM unpacks different codes")
    scales = scale.T.contiguous().to(torch.float16)
    if not torch.isfinite(scales).all() or not torch.equal(scales.to(torch.bfloat16).T, scale):
        raise RuntimeError(f"{prefix}: a scale is not exact in FP16")
    return {
        prefix + ".qweight": qweight,
        prefix + ".qzeros": torch.from_numpy(gptq_zeros(in_features // group, out_features)),
        prefix + ".scales": scales,
        prefix + ".g_idx": torch.arange(in_features, dtype=torch.int32) // group,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="S2 GPTQ checkpoint")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--artifact", type=Path, help="repack record JSON to write")
    args = parser.parse_args()
    require_platform("rtx3090_server")
    # export-environment only (not in the CPU development environment)
    safe_open = importlib.import_module("safetensors").safe_open
    save_file = importlib.import_module("safetensors.torch").save_file
    helpers = importlib.import_module("compressed_tensors.compressors.pack_quantized.helpers")
    unpack_from_int32 = helpers.unpack_from_int32
    _unpack_int4_gptq = importlib.import_module(
        "tensorrt_edgellm.checkpoint.repacking"
    )._unpack_int4_gptq
    _parse_quant = importlib.import_module("tensorrt_edgellm.config")._parse_quant

    build = json.loads(BUILD.read_text())
    weights = args.checkpoint / "model.safetensors"
    if sha256(weights) != build["weights"]["model.safetensors"]:
        raise RuntimeError("checkpoint does not match the committed S2 build record")
    config = json.loads((args.checkpoint / "config.json").read_text())
    scheme = config["quantization_config"]
    (group_spec,) = scheme["config_groups"].values()
    spec = group_spec["weights"]
    if (spec["num_bits"], spec["symmetric"], spec["type"], spec["strategy"]) != (
        4,
        True,
        "int",
        "group",
    ) or spec["actorder"] not in (None, "static"):
        raise RuntimeError(f"unsupported scheme: {spec}")
    group = int(spec["group_size"])

    tensors: dict[str, torch.Tensor] = {}
    converted: list[str] = []
    with safe_open(weights, framework="pt") as source:
        keys = list(source.keys())
        prefixes = sorted(k[: -len(".weight_packed")] for k in keys if k.endswith(".weight_packed"))
        for prefix in prefixes:
            tensors.update(convert(source, prefix, group, unpack_from_int32, _unpack_int4_gptq))
            converted.append(prefix)
        for key in keys:
            if not key.endswith(SUFFIXES):
                tensors[key] = source.get_tensor(key)

    if args.output.exists():
        raise RuntimeError(f"{args.output} exists; choose a new output directory")
    args.output.mkdir(parents=True)
    for item in args.checkpoint.iterdir():
        if item.is_file() and item.name not in {
            "model.safetensors",
            "config.json",
            "recipe.yaml",
            "SHA256SUMS",
        }:
            shutil.copy2(item, args.output / item.name)
    # transformers 5.14.1 (pinned by the exporter) cannot read per_layer_config
    config = to_global_head_dim(config)
    config["quantization_config"] = {
        "quant_method": "gptq",
        "bits": 4,
        "group_size": group,
        "sym": True,
        "desc_act": False,
        "checkpoint_format": "gptq",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, str(args.output / "model.safetensors"), metadata={"format": "pt"})
    sums = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(args.output.iterdir()) if p.is_file())
    (args.output / "SHA256SUMS").write_text(sums)

    parsed = _parse_quant(str(args.output), config)
    short = {p.split("language_model.", 1)[-1] for p in converted}
    excluded = set(parsed.excluded)
    if parsed.quant_type != "int4_gptq" or parsed.gptq_zero_point_offset != 0:
        raise RuntimeError(f"Edge-LLM reads the repack as {parsed}")
    if short & excluded:
        raise RuntimeError(f"Edge-LLM excludes quantized modules: {sorted(short & excluded)[:5]}")
    record = {
        "schema_version": "1.0",
        "gate": "S4",
        "platform": "rtx3090_server",
        "git_commit": git_commit(Path(".")),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "compressed_tensors": version("compressed-tensors"),
            "tensorrt_edgellm": "0.10.0 (git 71dd1bae032e70771265917ec74d3ff4cad07a10)",
            "licences": {"compressed-tensors": "Apache-2.0", "tensorrt-edgellm": "Apache-2.0"},
        },
        "source": {
            "build_record": str(BUILD),
            "path": str(args.checkpoint),
            "model_safetensors_sha256": build["weights"]["model.safetensors"],
            "calibration_split": build["calibration"]["source_split"],
        },
        "scheme": {"bits": 4, "group_size": group, "symmetric": True, "zero_point": 8},
        "converted_modules": len(converted),
        "config_translation": "text_config.per_layer_config -> global_head_dim (exact inverse)",
        "checks": {
            "codes_equal_compressed_tensors_unpack": True,
            "codes_equal_edgellm_gptq_unpack": True,
            "scales_exact_in_fp16": True,
            "edgellm_quant_type": parsed.quant_type,
            "edgellm_zero_point_offset": parsed.gptq_zero_point_offset,
            "edgellm_excluded_modules": len(excluded),
        },
        "output": str(args.output),
        "weights": {"model.safetensors": sha256(args.output / "model.safetensors")},
        "weights_bytes": (args.output / "model.safetensors").stat().st_size,
        "output_sha256sums_sha256": sha256(args.output / "SHA256SUMS"),
    }
    print(json.dumps(record, indent=1), flush=True)
    if args.artifact is not None:
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        args.artifact.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
