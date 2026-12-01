"""Gate S0 feasibility check for S1: can basal-omni-1.0-mini be LoRA-trained on image prompts and
merged back losslessly? (RTX 3090, `train_adapt` tiles only; a smoke test, not an adaptation
result.)

1. Read option-code logits for a few `train_adapt` probe tiles through the served eager path
   (`basal_runner.score`, basal's Gemma 4 graph) and through the transformers forward used for
   training (same prompt, same processor, same code readout): train/serve parity of the base model.
2. Attach LoRA (rank 8) to the text decoder's linear layers (basal's own target list), train a few
   steps with the served readout's loss (cross-entropy over the option-code logits at the answer
   position) on other `train_adapt` tiles.
3. Compare adapter-attached logits with the merged model (`merge_and_unload`) and the merged model
   through the served path again.

`cal_fit` and `val_eval` are never opened. The merged weights are not saved.

    uv run --extra server python benchmarks/scripts/lora_feasibility.py --model /path/to/snapshot \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from basal.finetune import lora_targets
from basal.readout import CodeReadout
from peft import LoraConfig, get_peft_model

from eo_triage.data import sar
from eo_triage.eval.parity import logit_parity
from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, sha256_file
from eo_triage.vlm import basal_runner, prompt

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")


def train_records(root: Path, lock: dict[str, Any]) -> list[dict[str, Any]]:
    path = root / "train_adapt.jsonl"
    if sha256_file(path) != lock["splits"]["train_adapt"]["records_sha256"]:
        raise ValueError("train_adapt records do not match the lockfile")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert all(r["split"] == "train_adapt" for r in rows)
    return rows


def body_for(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    linear = np.load(io.BytesIO((root / record["tile_relpath"]).read_bytes()), allow_pickle=False)
    png = sar.png_bytes(sar.false_color(linear))
    return basal_runner.request_body(prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, png)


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


def hf_logits(
    srv: Any, model: Any, inputs: dict[str, torch.Tensor], ids: list[int]
) -> torch.Tensor:
    """Option-code logits from the transformers forward (differentiable when grad is enabled)."""
    b = srv.backend
    model(**inputs, logits_to_keep=1)
    hidden = b._head_in[:, -1]
    readout = CodeReadout(b.head, b.softcap)
    rows, idx, _ = readout.rows([ids])
    with torch.autocast("cuda", enabled=False):
        result: torch.Tensor = readout.logits(hidden, rows)[0].index_select(0, idx[0])
        return result


def served(srv: Any, bodies: list[dict[str, Any]]) -> np.ndarray[Any, Any]:
    with torch.no_grad():
        return np.asarray([basal_runner.score(srv, body).option_logits for body in bodies])


def hf_all(srv: Any, model: Any, encoded: list[Any]) -> np.ndarray[Any, Any]:
    with torch.no_grad():
        return np.asarray(
            [hf_logits(srv, model, x, ids).float().cpu().numpy() for x, ids in encoded]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--out", type=Path, default=Path("artifacts/s0/lora_feasibility.json"))
    args = parser.parse_args()

    require_platform("rtx3090_server")
    basal_runner.verify_snapshot(args.model, full=False)
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    records = train_records(args.root, lock)
    rng = random.Random(0)
    rng.shuffle(records)
    probe_records = records[: args.probes]
    fit_records = records[args.probes : args.probes + args.train]

    torch.manual_seed(0)
    srv = basal_runner.load_server(args.model)
    base_model = srv.backend.model
    probe_bodies = [body_for(args.root, r) for r in probe_records]
    probe_encoded = [encode(srv, body) for body in probe_bodies]
    fit_encoded = [encode(srv, body_for(args.root, r)) for r in fit_records]
    fit_labels = [int(r["label"]) for r in fit_records]

    served_base = served(srv, probe_bodies)
    hf_base = hf_all(srv, base_model, probe_encoded)

    targets = lora_targets(base_model)
    peft_model = get_peft_model(
        base_model,
        LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, target_modules=targets),
    )
    params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    peft_model.train()
    losses: list[float] = []
    start = time.perf_counter()
    for step in range(args.steps):
        i = step % len(fit_encoded)
        inputs, ids = fit_encoded[i]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = hf_logits(srv, peft_model, inputs, ids)
        loss = F.cross_entropy(logits[None], torch.tensor([fit_labels[i]], device=logits.device))
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    peak_train_gib = torch.cuda.max_memory_allocated() / 2**30
    peft_model.eval()

    hf_adapter = hf_all(srv, peft_model, probe_encoded)
    merged = peft_model.merge_and_unload()
    if merged is not base_model:
        raise RuntimeError("merge_and_unload returned a new model object")
    hf_merged = hf_all(srv, merged, probe_encoded)
    served_merged = served(srv, probe_bodies)

    def parity(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> dict[str, float]:
        return logit_parity(a, b)

    half = max(1, len(losses) // 4)
    result = {
        "gate": "S0",
        "check": "lora_trainability_and_merge_smoke",
        "platform": "rtx3090_server",
        "status": "measured",
        "splits_read": ["train_adapt"],
        "model": {
            "id": basal_runner.MODEL_ID,
            "revision": basal_runner.MODEL_REVISION,
            "weights_sha256": basal_runner.WEIGHTS_SHA256,
        },
        "lora": {
            "rank": args.rank,
            "alpha": 2 * args.rank,
            "target_modules": len(targets),
            "trainable_parameters": int(sum(p.numel() for p in params)),
            "steps": args.steps,
            "batch_size": 1,
            "lr": args.lr,
            "train_tiles": len(fit_encoded),
            "loss_first_quarter_mean": float(np.mean(losses[:half])),
            "loss_last_quarter_mean": float(np.mean(losses[-half:])),
            "losses": losses,
            "train_seconds": train_seconds,
            "peak_train_vram_gib": peak_train_gib,
        },
        "probe_tiles": len(probe_encoded),
        "parity": {
            "base_served_vs_hf_forward": parity(served_base, hf_base),
            "adapter_vs_merged_hf_forward": parity(hf_adapter, hf_merged),
            "merged_hf_forward_vs_merged_served": parity(hf_merged, served_merged),
            "base_served_vs_merged_served": parity(served_base, served_merged),
        },
        "versions": {
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "peft": __import__("peft").__version__,
            "transformers": __import__("transformers").__version__,
        },
        "lock_sha256": sha256_file(args.lock),
        "git_commit": git_commit(Path(".")),
        "command": command_line(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("lora", "parity")}, indent=1)[:3000])


if __name__ == "__main__":
    main()
