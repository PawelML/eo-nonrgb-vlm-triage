"""Train the non-VLM baselines (spectral logistic rule, ResNet-18) on `train_adapt` only.

Writes `cnn_best.pt`, `cnn_logits.npz`, `spectral_logits.npz` and `train_log.json` to `--out-dir`.
Logits are produced for the internal holdout, `cal_fit` and `val_eval`. No metrics are computed
here: the shared evaluator does that.

Usage (workstation):

    uv run python benchmarks/scripts/train_baselines.py \
        --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision

from eo_triage.baseline.cnn import build_resnet18, predict_logits, time_inference, train
from eo_triage.baseline.data import INTERNAL_SALT, internal_holdout, load_records, load_tile
from eo_triage.baseline.features import N_FEATURES, fit_logistic, tile_features
from eo_triage.data import taxonomy
from eo_triage.data.splits import SPLITS, assert_no_leakage
from eo_triage.platform import require_platform
from eo_triage.provenance import command_line, git_commit, portable, sha256_file

DEFAULT_OUT_DIR = Path("/data/eo-nonrgb-vlm-triage/build/s0/baselines")
HOLDOUT_FRACTION = 0.15
SMOKE_FIT = 256
SMOKE_HOLDOUT = 128
SMOKE_EPOCHS = 2
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
LOGISTIC_L2 = 1e-3
LOGISTIC_ITERS = 2000
LOGISTIC_LR = 0.5
EVAL_SPLITS = ("holdout", "cal_fit", "val_eval")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="dataset root (eo-triage-v1)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"first {SMOKE_FIT} fit and {SMOKE_HOLDOUT} holdout records, {SMOKE_EPOCHS} epochs",
    )
    return parser.parse_args(argv)


def _labels(records: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(r["label"]) for r in records], dtype=np.int64)


def _npz_arrays(
    name: str, records: Sequence[dict[str, Any]], logits: np.ndarray
) -> dict[str, np.ndarray]:
    return {
        f"{name}_sample_ids": np.asarray([str(r["sample_id"]) for r in records], dtype=np.str_),
        f"{name}_labels": _labels(records),
        f"{name}_logits": np.asarray(logits, dtype=np.float32),
    }


def _gpu_name(device: str) -> str | None:
    if torch.device(device).type != "cuda":
        return None
    return str(torch.cuda.get_device_name(torch.device(device)))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root: Path = args.root
    out_dir: Path = args.out_dir
    is_cuda = torch.device(args.device).type == "cuda"
    platform = "rtx3090_server" if is_cuda else "cpu_only"
    require_platform(platform)
    epochs = SMOKE_EPOCHS if args.smoke else args.epochs

    # 1. Load all splits and refuse any leakage before anything is trained.
    splits = {name: load_records(root, name) for name in SPLITS}
    assert_no_leakage([record for name in SPLITS for record in splits[name]])

    # 2. Internal holdout, carved out of train_adapt only.
    fit, holdout = internal_holdout(splits["train_adapt"], fraction=HOLDOUT_FRACTION)
    if args.smoke:
        fit = fit[:SMOKE_FIT]
        holdout = holdout[:SMOKE_HOLDOUT]
    cal_fit = splits["cal_fit"]
    val_eval = splits["val_eval"]
    eval_records = {"holdout": holdout, "cal_fit": cal_fit, "val_eval": val_eval}
    print(
        f"records: fit={len(fit)} holdout={len(holdout)} "
        f"cal_fit={len(cal_fit)} val_eval={len(val_eval)} epochs={epochs} device={args.device}"
    )

    # 3a. Spectral logistic rule: fit on the fit part only, then predict the evaluation splits.
    fit_features = np.stack([tile_features(load_tile(root, r)) for r in fit])
    spectral = fit_logistic(
        fit_features,
        _labels(fit),
        num_classes=len(taxonomy.CLASSES),
        l2=LOGISTIC_L2,
        iters=LOGISTIC_ITERS,
        lr=LOGISTIC_LR,
    )
    spectral_logits: dict[str, np.ndarray] = {}
    for name in EVAL_SPLITS:
        features = np.stack([tile_features(load_tile(root, r)) for r in eval_records[name]])
        spectral_logits[name] = spectral.logits(features).astype(np.float32)
    print(f"spectral: {N_FEATURES} features, {len(fit)} training rows")

    # 3b. ResNet-18: train on fit with holdout epoch selection, then predict.
    torch.manual_seed(args.seed)
    model = build_resnet18(in_channels=2, num_classes=len(taxonomy.CLASSES))
    result = train(
        model,
        fit,
        holdout,
        root,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        seed=args.seed,
        device=args.device,
    )
    model.load_state_dict(result.best_state)
    cnn_logits = {
        name: predict_logits(model, eval_records[name], root, args.device) for name in EVAL_SPLITS
    }
    best = result.history[result.best_epoch - 1]
    print(
        f"cnn: best epoch {result.best_epoch}/{epochs} "
        f"holdout_macro_f1={best['holdout_macro_f1']:.4f} holdout_loss={best['holdout_loss']:.4f}"
    )

    timing: dict[str, Any] | None = None
    if is_cuda:
        timing = time_inference(model, load_tile(root, fit[0]), args.device)
        print(
            "cnn timing (batch 1): model_only p50={:.3f} ms, end_to_end p50={:.3f} ms".format(
                timing["model_only"]["p50_ms"], timing["end_to_end"]["p50_ms"]
            )
        )

    # 4. Write artifacts to the build directory (never artifacts/).
    out_dir.mkdir(parents=True, exist_ok=True)
    cnn_pt = out_dir / "cnn_best.pt"
    torch.save(result.best_state, cnn_pt)
    npz_paths: dict[str, Path] = {}
    for stem, logits in (("cnn_logits", cnn_logits), ("spectral_logits", spectral_logits)):
        arrays: dict[str, np.ndarray] = {}
        for name in EVAL_SPLITS:
            arrays.update(_npz_arrays(name, eval_records[name], logits[name]))
        path = out_dir / f"{stem}.npz"
        # numpy's savez stub reserves `allow_pickle`, so the keyword-unpacking is flagged.
        np.savez(path, **arrays)  # type: ignore[arg-type]
        npz_paths[path.name] = path

    counts = {
        "train_adapt": len(splits["train_adapt"]),
        "fit": len(fit),
        "holdout": len(holdout),
        "cal_fit": len(cal_fit),
        "val_eval": len(val_eval),
    }
    label_counts = {
        name: {
            str(k): v
            for k, v in sorted(Counter(int(r["label"]) for r in eval_records[name]).items())
        }
        for name in EVAL_SPLITS
    }
    label_counts["fit"] = {
        str(k): v for k, v in sorted(Counter(int(r["label"]) for r in fit).items())
    }
    log: dict[str, Any] = {
        "platform": platform,
        "git_commit": git_commit(Path(".")),
        "command": command_line(),
        "dataset_root": portable(str(root)),
        "seed": args.seed,
        "device": args.device,
        "smoke": bool(args.smoke),
        "classes": list(taxonomy.CLASSES),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "cosine annealing, stepped per epoch, T_max=epochs",
            "augmentation": "random hflip, vflip, rot90 (training only)",
            "precision": "bf16 autocast on cuda, fp32 otherwise (eval always fp32)",
            "selection": "best holdout macro-F1, ties to lower holdout loss",
            "holdout_fraction": HOLDOUT_FRACTION,
            "holdout_salt": INTERNAL_SALT,
            "logistic": {"l2": LOGISTIC_L2, "iters": LOGISTIC_ITERS, "lr": LOGISTIC_LR},
            "cnn": "torchvision resnet18, weights=None, conv1 in_channels=2",
        },
        "best_epoch": result.best_epoch,
        "history": result.history,
        "counts": counts,
        "label_counts": label_counts,
        "cnn_timing": timing,
        "cnn_parameters": int(sum(p.numel() for p in model.parameters())),
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": _gpu_name(args.device),
        },
        "sha256": {
            "cnn_best.pt": sha256_file(cnn_pt),
            **{name: sha256_file(path) for name, path in npz_paths.items()},
        },
    }
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_dir} (cnn_best.pt, cnn_logits.npz, spectral_logits.npz, train_log.json)")
    print(f"counts: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
