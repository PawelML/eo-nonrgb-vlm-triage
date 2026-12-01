"""ResNet-18 baseline: training with internal-holdout selection, prediction and Rule-1 timing.

Only `train` ever sees holdout labels, and only for epoch selection. `predict_logits` is meant for
`cal_fit` and `val_eval` after training has finished.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from torch import nn
from torch.utils.data import Dataset

from eo_triage.baseline.data import load_tile
from eo_triage.data import sar, taxonomy
from eo_triage.data.taxonomy import TILE

MIN_WARMUP = 20
MIN_ITERS = 200
"""Measurement Rule 1: at least 20 warm-up and 200 timed iterations."""


def build_resnet18(in_channels: int = 2, num_classes: int = 3) -> nn.Module:
    """torchvision ResNet-18 from scratch (no pretrained weights), with a `in_channels` stem."""
    model: nn.Module = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    old = model.conv1
    if not isinstance(old, nn.Conv2d):
        raise TypeError("torchvision resnet18 stem is expected to be an nn.Conv2d")
    model.conv1 = nn.Conv2d(
        in_channels,
        old.out_channels,
        kernel_size=(int(old.kernel_size[0]), int(old.kernel_size[1])),
        stride=(int(old.stride[0]), int(old.stride[1])),
        padding=(int(old.padding[0]), int(old.padding[1])),
        bias=old.bias is not None,
    )
    return model


def labels_tensor(records: Sequence[Mapping[str, Any]]) -> torch.Tensor:
    return torch.as_tensor([int(r["label"]) for r in records], dtype=torch.long)


class TileDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """All tiles of `records`, preloaded once as float32 `sar.baseline_input` tensors."""

    def __init__(self, records: Sequence[Mapping[str, Any]], root: Path) -> None:
        self.images = torch.empty((len(records), 2, TILE, TILE), dtype=torch.float32)
        for index, record in enumerate(records):
            self.images[index] = torch.from_numpy(sar.baseline_input(load_tile(root, record)))
        self.labels = labels_tensor(records)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]


def geometric_augment(image: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Random horizontal flip, vertical flip and rot90. Flood fractions are invariant to these."""
    if rng.random() < 0.5:
        image = torch.flip(image, dims=(-1,))
    if rng.random() < 0.5:
        image = torch.flip(image, dims=(-2,))
    return torch.rot90(image, int(rng.integers(4)), dims=(-2, -1))


def iter_batches(
    dataset: TileDataset, batch_size: int, *, rng: np.random.Generator | None = None
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Batches in order (eval) or shuffled and augmented with `rng` (training)."""
    n = len(dataset)
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for start in range(0, n, batch_size):
        index = torch.as_tensor(order[start : start + batch_size], dtype=torch.long)
        images = dataset.images[index]
        labels = dataset.labels[index]
        if rng is not None:
            images = torch.stack([geometric_augment(image, rng) for image in images])
        yield images, labels


def macro_f1(
    y_true: npt.NDArray[np.integer[Any]], y_pred: npt.NDArray[np.integer[Any]], k: int
) -> float:
    """Unweighted mean of per-class F1. A class with no true and no predicted rows scores 0."""
    scores: list[float] = []
    for c in range(k):
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2.0 * tp / denom)
    return float(np.mean(scores))


@dataclass(frozen=True)
class TrainResult:
    best_state: dict[str, torch.Tensor]
    """CPU copy of the state dict of the selected epoch."""
    best_epoch: int
    """1-based epoch number of the selected state."""
    history: list[dict[str, float]]
    """One entry per epoch: epoch, lr, train_loss, holdout_loss, holdout_macro_f1 and accuracy."""


def _autocast(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _logits_for(
    model: nn.Module, dataset: TileDataset, device: torch.device, batch_size: int
) -> torch.Tensor:
    """Eval-mode float32 logits on the CPU, no augmentation, no autocast."""
    model.eval()
    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for images, _ in iter_batches(dataset, batch_size):
            outputs.append(model(images.to(device)).float().cpu())
    return torch.cat(outputs, dim=0)


def train(
    model: nn.Module,
    fit_records: Sequence[Mapping[str, Any]],
    holdout_records: Sequence[Mapping[str, Any]],
    root: Path,
    *,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: str = "cuda",
) -> TrainResult:
    """Train on `fit_records`; select the epoch by holdout macro-F1 (ties: lower holdout loss)."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")
    if not fit_records or not holdout_records:
        raise ValueError("fit and holdout records must both be non-empty")
    torch.manual_seed(seed)
    dev = torch.device(device)
    fit_ds = TileDataset(fit_records, root)
    holdout_ds = TileDataset(holdout_records, root)
    holdout_labels = holdout_ds.labels.numpy()
    num_classes = len(taxonomy.CLASSES)

    model.to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history: list[dict[str, float]] = []
    best_key: tuple[float, float] | None = None
    best_state: dict[str, torch.Tensor] = {}
    best_epoch = 0

    for epoch in range(epochs):
        rng = np.random.default_rng(seed + epoch)
        epoch_lr = float(optimizer.param_groups[0]["lr"])
        model.train()
        loss_sum = 0.0
        seen = 0
        for images, labels in iter_batches(fit_ds, batch_size, rng=rng):
            images = images.to(dev, non_blocking=True)
            labels = labels.to(dev, non_blocking=True)
            with _autocast(dev):
                logits = model(images)
            loss = F.cross_entropy(logits.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            loss_sum += float(loss.detach()) * labels.shape[0]
            seen += int(labels.shape[0])
        scheduler.step()

        holdout_logits = _logits_for(model, holdout_ds, dev, batch_size=128)
        holdout_loss = float(F.cross_entropy(holdout_logits, holdout_ds.labels))
        predictions = holdout_logits.argmax(dim=1).numpy()
        f1 = macro_f1(holdout_labels, predictions, num_classes)
        accuracy = float(np.mean(predictions == holdout_labels))
        history.append(
            {
                "epoch": float(epoch + 1),
                "lr": epoch_lr,
                "train_loss": loss_sum / max(seen, 1),
                "holdout_loss": holdout_loss,
                "holdout_macro_f1": f1,
                "holdout_accuracy": accuracy,
            }
        )
        key = (f1, -holdout_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return TrainResult(best_state=best_state, best_epoch=best_epoch, history=history)


def predict_logits(
    model: nn.Module,
    records: Sequence[Mapping[str, Any]],
    root: Path,
    device: str,
    batch_size: int = 128,
) -> npt.NDArray[np.float32]:
    """Float32 logits (N, 3) in eval mode, fp32 (no autocast), no augmentation."""
    if not records:
        return np.zeros((0, len(taxonomy.CLASSES)), dtype=np.float32)
    dataset = TileDataset(records, root)
    logits = _logits_for(model, dataset, torch.device(device), batch_size)
    if logits.shape[0] != len(records):
        raise RuntimeError("prediction count does not match the record count")
    return logits.numpy().astype(np.float32)


def _stats(times_ms: list[float], warmup: int, iters: int, timer: str) -> dict[str, Any]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": mean_ms,
        "tiles_per_s": 1000.0 / mean_ms,
        "warmup": warmup,
        "iters": iters,
        "batch_size": 1,
        "timer": timer,
    }


def _time_with_events(fn: Callable[[], Any], warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        # torch's Event constructor is untyped in the installed stubs.
        start = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
    return times


def _time_wall_clock(fn: Callable[[], Any], warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def time_inference(
    model: nn.Module,
    example: npt.NDArray[np.floating[Any]],
    device: str,
    warmup: int = MIN_WARMUP,
    iters: int = MIN_ITERS,
) -> dict[str, Any]:
    """Batch-1 latency on CUDA for two variants (Rule 1: synchronised, p50/p95/p99 and tiles/s).

    `model_only` times the forward pass alone with CUDA events on a tensor already on the GPU.
    `end_to_end` times `sar.baseline_input` on the CPU, the H2D copy, forward, softmax and `.cpu()`,
    bracketed by `torch.cuda.synchronize()` and `time.perf_counter()` (CPU work is not GPU-timed).
    """
    if warmup < MIN_WARMUP or iters < MIN_ITERS:
        raise ValueError(f"Rule 1 needs warmup >= {MIN_WARMUP} and iters >= {MIN_ITERS}")
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("timing is defined for CUDA devices only")
    if example.shape != (2, TILE, TILE):
        raise ValueError(f"expected a linear (2, {TILE}, {TILE}) example")
    model.to(dev)
    model.eval()
    resident = torch.from_numpy(sar.baseline_input(example))[None].to(dev)

    def model_only() -> torch.Tensor:
        out: torch.Tensor = model(resident)
        return out

    def end_to_end() -> torch.Tensor:
        batch = torch.from_numpy(sar.baseline_input(example))[None].to(dev)
        probs = torch.softmax(model(batch).float(), dim=1)
        return probs.cpu()

    with torch.no_grad():
        model_times = _time_with_events(model_only, warmup, iters)
        e2e_times = _time_wall_clock(end_to_end, warmup, iters)
    return {
        "model_only": _stats(model_times, warmup, iters, "cuda_events"),
        "end_to_end": _stats(e2e_times, warmup, iters, "perf_counter_with_cuda_synchronize"),
    }
