"""Gate S1: train a LoRA adapter for basal-omni-1.0-mini on `train_adapt` (RTX 3090).

Reads only `train_adapt`: the `fit` part trains, the internal country `holdout` (the same one the S0
ResNet-18 used) selects the checkpoint. `cal_fit` and `val_eval` are never opened. Writes to
`--out-root/<run-name>/`: `run.json` (config, curve, best checkpoint, hygiene, provenance) and the
best adapter (`best_adapter/`), plus the holdout logits of the best checkpoint.

    uv run --extra server python benchmarks/scripts/train_lora.py --model <snapshot> \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1 --run-name a1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from peft import LoraConfig, get_peft_model

from eo_triage.baseline.data import internal_holdout, load_records, load_tile
from eo_triage.data import sar, taxonomy
from eo_triage.eval.metrics import macro_f1, nll, softmax
from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable, sha256_file
from eo_triage.vlm import basal_runner, lora, prompt

LOCK = Path("benchmarks/frozen/eo-triage-v1.lock.json")
OUT_ROOT = Path("/data/eo-nonrgb-vlm-triage/build/s1/runs")


def body_for(linear: np.ndarray[Any, Any]) -> dict[str, Any]:
    png = sar.png_bytes(sar.false_color(linear))
    return basal_runner.request_body(prompt.STATE, prompt.INSTRUCTIONS, prompt.OPTIONS, png)


def evaluate(
    srv: Any, model: Any, root: Path, records: list[dict[str, Any]]
) -> tuple[dict[str, Any], np.ndarray[Any, Any]]:
    """Holdout metrics and logits (no augmentation, no grad, eval mode)."""
    model.eval()
    out = []
    with torch.no_grad():
        for record in records:
            inputs, ids = lora.encode(srv, body_for(load_tile(root, record)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(lora.option_logits(srv, model, inputs, ids).float().cpu().numpy())
    logits = np.asarray(out, dtype=np.float64)
    labels = np.asarray([int(r["label"]) for r in records])
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    hazard = np.isin(labels, taxonomy.HAZARD)
    metrics = {
        "macro_f1": macro_f1(pred, labels, len(taxonomy.CLASSES)),
        "nll": nll(probs, labels),
        "accuracy": float(np.mean(pred == labels)),
        "hazard_recall_any_class": float(np.mean(np.isin(pred[hazard], taxonomy.HAZARD))),
        "predicted_class_share": [float(np.mean(pred == k)) for k in range(len(taxonomy.CLASSES))],
    }
    return metrics, logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--scope", choices=lora.SCOPES, default="decoder")
    parser.add_argument("--class-weights", choices=("none", "inv_sqrt"), default="none")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=250, help="optimizer steps")
    parser.add_argument("--accum", type=int, default=8, help="tiles per optimizer step")
    parser.add_argument("--warmup", type=int, default=20, help="warm-up optimizer steps")
    parser.add_argument("--eval-every", type=int, default=125, help="optimizer steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-at-start", action="store_true", help="also score the base model")
    parser.add_argument(
        "--no-grad-checkpointing", action="store_true", help="keep all activations (more memory)"
    )
    parser.add_argument("--max-train-tiles", type=int, default=0, help="smoke: cap fit tiles")
    parser.add_argument("--max-holdout-tiles", type=int, default=0, help="smoke: cap holdout")
    args = parser.parse_args()

    commit = git_commit(Path("."))  # at start: the code this run executes
    require_platform("rtx3090_server")
    basal_runner.verify_snapshot(args.model, full=False)
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    train_path = args.root / "train_adapt.jsonl"
    if sha256_file(train_path) != lock["splits"]["train_adapt"]["records_sha256"]:
        raise ValueError("train_adapt records do not match the lockfile")
    records = load_records(args.root, "train_adapt")
    fit, holdout = internal_holdout(records, fraction=0.15)
    if args.max_train_tiles:  # evenly spaced, so every class stays present
        fit = fit[:: max(1, len(fit) // args.max_train_tiles)][: args.max_train_tiles]
    if args.max_holdout_tiles:
        holdout = holdout[:: max(1, len(holdout) // args.max_holdout_tiles)][
            : args.max_holdout_tiles
        ]
    run_dir = args.out_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    srv = basal_runner.load_server(args.model)
    base = srv.backend.model
    targets = lora.target_modules(base, args.scope)
    model = get_peft_model(
        base,
        LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            target_modules=targets,
        ),
    )
    if not args.no_grad_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    weights = lora.class_weights(
        [int(r["label"]) for r in fit], len(taxonomy.CLASSES), args.class_weights
    )
    weight_t = torch.tensor(weights, device="cuda", dtype=torch.float32)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return float((step + 1) / args.warmup)
        progress = float((step - args.warmup) / max(1, args.steps - args.warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    order: list[int] = []
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tiles_seen = 0
    running: list[float] = []

    def checkpoint(step: int) -> None:
        nonlocal best
        metrics, logits = evaluate(srv, model, args.root, holdout)
        entry = {
            "step": step,
            "tiles_seen": tiles_seen,
            "epochs": tiles_seen / len(fit),
            "train_loss": float(np.mean(running)) if running else None,
            "lr": scheduler.get_last_lr()[0],
            "seconds": time.perf_counter() - start,
            "holdout": metrics,
        }
        history.append(entry)
        running.clear()
        print(json.dumps({k: entry[k] for k in ("step", "train_loss")} | metrics), file=sys.stderr)
        key = (metrics["macro_f1"], -metrics["nll"])
        if best is None or key > (best["holdout"]["macro_f1"], -best["holdout"]["nll"]):
            best = entry
            model.save_pretrained(run_dir / "best_adapter")
            np.savez(
                run_dir / "best_holdout_logits.npz",
                sample_ids=np.asarray([r["sample_id"] for r in holdout]),
                labels=np.asarray([int(r["label"]) for r in holdout], dtype=np.int64),
                logits=logits,
            )
        model.train()

    if args.eval_at_start:
        checkpoint(0)
    for step in range(1, args.steps + 1):
        for _ in range(args.accum):
            if not order:
                order = list(rng.permutation(len(fit)))
            record = fit[order.pop()]
            inputs, ids = lora.encode(
                srv, body_for(lora.augment(load_tile(args.root, record), rng))
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = lora.option_logits(srv, model, inputs, ids)
            target = torch.tensor([int(record["label"])], device=logits.device)
            loss = F.cross_entropy(logits[None], target, weight=weight_t) / args.accum
            loss.backward()
            running.append(float(loss.detach()) * args.accum)
            tiles_seen += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if step % args.eval_every == 0 or step == args.steps:
            checkpoint(step)
    torch.cuda.synchronize()
    assert best is not None

    result = {
        "gate": "S1",
        "row": "lora_run",
        "run_name": args.run_name,
        "platform": "rtx3090_server",
        "splits_read": ["train_adapt"],
        "hygiene": {
            "fit_tiles": len(fit),
            "holdout_tiles": len(holdout),
            "holdout_groups": sorted({str(r["scene_group_id"]) for r in holdout}),
            "fit_groups": sorted({str(r["scene_group_id"]) for r in fit}),
            "cal_fit_or_val_eval_opened": False,
        },
        "config": {
            "scope": args.scope,
            "target_modules": len(targets),
            "trainable_parameters": int(sum(p.numel() for p in params)),
            "rank": args.rank,
            "alpha": args.alpha,
            "dropout": args.dropout,
            "lr": args.lr,
            "schedule": f"linear warm-up {args.warmup} steps, cosine to 0",
            "steps": args.steps,
            "accum": args.accum,
            "class_weights": args.class_weights,
            "class_weight_values": weights,
            "augmentation": "random h/v flip and rot90 of the linear tile",
            "seed": args.seed,
            "precision": "bf16 weights + bf16 autocast, fp32 option readout and loss",
            "gradient_checkpointing": not args.no_grad_checkpointing,
        },
        "best": best,
        "history": history,
        "train_seconds": time.perf_counter() - start,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "model": {
            "id": basal_runner.MODEL_ID,
            "revision": basal_runner.MODEL_REVISION,
            "weights_sha256": basal_runner.WEIGHTS_SHA256,
        },
        "versions": {
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "peft": __import__("peft").__version__,
            "transformers": __import__("transformers").__version__,
        },
        "dataset_root": portable(str(args.root)),
        "lock_sha256": sha256_file(args.lock),
        "git_commit": commit,
        "command": command_line(),
    }
    (run_dir / "run.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"best": best, "peak_vram_gib": result["peak_vram_gib"]}, indent=1))


if __name__ == "__main__":
    main()
