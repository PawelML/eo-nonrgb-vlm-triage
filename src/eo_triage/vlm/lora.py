"""Image-aware LoRA for basal-omni-1.0-mini: served-prompt encoding, the served option-logit readout
as a differentiable training signal, target selection, fp32 merge and basal snapshot export.

The training forward is the transformers model the basal eager backend holds (`srv.backend.model`);
the readout is basal's `CodeReadout` on the output head's input, in fp32, exactly as served.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from basal.finetune import copy_side_files, lora_targets
from basal.readout import CodeReadout

from eo_triage.vlm import basal_runner

SCOPES = ("decoder", "decoder+projector", "decoder+projector+vision")
PROJECTOR = "model.embed_vision.embedding_projection"
_VISION_LINEAR = re.compile(r"^model\.vision_tower\.encoder\.layers\.\d+\..+\.linear$")


def encode(srv: Any, body: dict[str, Any]) -> tuple[dict[str, torch.Tensor], list[int]]:
    """The served prompt as transformers inputs (the eager backend's own media encoding)."""
    b = srv.backend
    messages, ids, media, _, _ = basal_runner.prepare(srv, body)
    text = (
        b.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        + b.prefill
    )
    enc = b.proc(
        text=[text],
        images=[media["images"]],
        images_kwargs={"max_soft_tokens": media["max_soft_tokens"]},
        return_tensors="pt",
    )
    inputs = {
        k: (v.to(b.dev, b.model.dtype) if v.is_floating_point() else v.to(b.dev))
        for k, v in enc.items()
        if isinstance(v, torch.Tensor)
    }
    (option_ids,) = ids
    return inputs, list(option_ids)


def option_logits(
    srv: Any, model: Any, inputs: dict[str, torch.Tensor], ids: list[int]
) -> torch.Tensor:
    """Option-code logits [k] in fp32 from the transformers forward (differentiable under grad).

    The backend's forward hook on the output head (`_grab`) stores the head's input; the head itself
    only runs on the last position (`logits_to_keep=1`)."""
    b = srv.backend
    model(**inputs, logits_to_keep=1)
    hidden = b._head_in[:, -1]
    readout = CodeReadout(b.head, b.softcap)
    rows, idx, _ = readout.rows([ids])
    with torch.autocast("cuda", enabled=False):
        result: torch.Tensor = readout.logits(hidden, rows)[0].index_select(0, idx[0])
    return result


def target_modules(model: Any, scope: str) -> list[str]:
    """LoRA target module names for a scope in `SCOPES` (decoder = basal's own target list)."""
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; expected one of {SCOPES}")
    names = list(lora_targets(model))
    linear = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    if "projector" in scope:
        if PROJECTOR not in linear:
            raise ValueError(f"{PROJECTOR} is not an nn.Linear in this model")
        names.append(PROJECTOR)
    if scope.endswith("+vision"):
        names += sorted(n for n in linear if _VISION_LINEAR.match(n))
    return names


def class_weights(labels: Sequence[int], num_classes: int, mode: str) -> list[float]:
    """Per-class loss weights: `none` (all 1) or `inv_sqrt` (1/sqrt(frequency), mean 1 over the
    training data)."""
    if mode == "none":
        return [1.0] * num_classes
    if mode != "inv_sqrt":
        raise ValueError(f"unknown class weighting {mode!r}")
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    if (counts == 0).any():
        raise ValueError("every class needs at least one training tile")
    raw = 1.0 / np.sqrt(counts / counts.sum())
    # normalise so the expected weight over the training data is 1
    raw = raw / float((raw * counts).sum() / counts.sum())
    return [float(x) for x in raw]


def weighted_ce(logits: torch.Tensor, target: int, weights: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of one tile scaled by its class weight.

    `F.cross_entropy(..., weight=w)` with the default mean reduction divides by the weight of the
    targets present, so for a single tile per backward pass the weight cancels out; the weight is
    applied explicitly here instead (weights are normalised to mean 1 over the training data)."""
    ce = torch.nn.functional.cross_entropy(
        logits[None].float(), torch.tensor([target], device=logits.device)
    )
    return weights[target] * ce


def augment(linear: npt.NDArray[np.float32], rng: np.random.Generator) -> npt.NDArray[np.float32]:
    """Random horizontal / vertical flip and 90° rotation of a (2, H, W) tile (label-invariant)."""
    out = linear
    if rng.random() < 0.5:
        out = out[:, :, ::-1]
    if rng.random() < 0.5:
        out = out[:, ::-1, :]
    out = np.rot90(out, int(rng.integers(4)), axes=(1, 2))
    return np.ascontiguousarray(out, dtype=np.float32)


@torch.no_grad()
def merge_fp32(peft_model: Any, adapter: str = "default") -> Any:
    """Fold every LoRA delta into its base weight in fp32 (`W + scale * B @ A`, one rounding to the
    weight's dtype), then drop the LoRA modules. Returns the plain base model."""
    merged = 0
    for module in peft_model.modules():
        lora_a = getattr(module, "lora_A", None)
        if lora_a is None or adapter not in lora_a:
            continue
        if getattr(module, "fan_in_fan_out", False):
            raise ValueError("fan_in_fan_out LoRA layers are not supported")
        a = lora_a[adapter].weight.float()
        b = module.lora_B[adapter].weight.float()
        scale = float(module.scaling[adapter])
        weight = module.get_base_layer().weight
        weight.copy_((weight.float() + scale * (b @ a)).to(weight.dtype))
        merged += 1
    if merged == 0:
        raise ValueError("no LoRA layers found to merge")
    return peft_model.unload()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def finetuned_record(run: dict[str, Any]) -> dict[str, Any]:
    """The `finetuned` entry of a merged snapshot's `basal.json`, from the training run record."""
    return {
        "base": f"{basal_runner.MODEL_ID}@{basal_runner.MODEL_REVISION}",
        "method": (
            f"LoRA rank {run['config']['rank']} alpha {run['config']['alpha']}, scope "
            f"{run['config']['scope']}, merged in fp32 (eo-nonrgb-vlm-triage S1)"
        ),
        "train_split": "eo-triage-v1 train_adapt (fit part)",
        "run": run["run_name"],
        "best_step": run["best"]["step"],
    }


def save_snapshot(model: Any, base: Path, out: Path, finetuned: dict[str, Any]) -> dict[str, str]:
    """Write a basal-loadable snapshot of `model` (as basal-finetune does) plus a SHA256SUMS
    manifest; returns {relative path: sha256}."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        if old.is_file():
            old.unlink()
    copy_side_files(base, out)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="40GB")
    meta = json.loads((base / "basal.json").read_text(encoding="utf-8"))
    meta.pop("test_metrics", None)
    meta.pop("calibration", None)
    meta["finetuned"] = finetuned
    (out / "basal.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    calibration = {
        "prompt": meta.get("prompt", 2),
        "temperature_per_prim": {},
        "thresholds": {},
        "source_tag": "uncalibrated LoRA merge (eo-nonrgb-vlm-triage S1); calibration is Gate S3",
    }
    (out / "CALIBRATION.json").write_text(json.dumps(calibration, indent=1) + "\n")
    sums = {
        p.name: sha256_file(p)
        for p in sorted(out.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    }
    (out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
    return sums
