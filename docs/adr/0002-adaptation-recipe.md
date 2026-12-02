# ADR-0002 — Adaptation recipe for basal-omni-1.0-mini on Sentinel-1 SAR

**Status:** Accepted for Gate S1 (2026-12-02). The recipe and the final checkpoint were chosen on the
internal country holdout of `train_adapt` only, before the adapted model read `cal_fit` or
`val_eval`. Spec and full decision log: [`docs/specs/s1-adaptation.md`](../specs/s1-adaptation.md).

## 1. Training signal: the served decision, not text generation

- One request per tile, built exactly as served (`basal_runner.request_body`, the eager backend's
  own image encoding, prefill `{"answer": "`).
- Loss: cross-entropy over the three option-code logits that basal's `CodeReadout` reads at the
  answer position, computed in fp32. The model is trained on the very quantity it is scored on, so
  there is no generation/decoding mismatch between training and serving.
- BF16 weights, BF16 autocast, AdamW (no weight decay), linear warm-up then cosine decay to 0,
  gradient clipping 1.0, 8 tiles per optimizer step (gradient accumulation, batch 1),
  non-reentrant gradient checkpointing, random flips / 90° rotations of the linear tile.

## 2. Data hygiene

| Step | Splits read |
| --- | --- |
| Ablation b1–b5 and final run f1 (training) | `train_adapt` fit part (6,392 tiles) |
| Recipe and checkpoint selection | `train_adapt` internal holdout (1,132 tiles, whole country groups; the same holdout that selected the S0 ResNet-18 epoch) |
| Merge and export parity | `train_adapt` internal holdout (64 probe tiles) |
| Logits for Gate S3 calibration | `cal_fit`, read once by the frozen merged model |
| Final scoring | `val_eval`, read once by the frozen merged model |

## 3. Ablation (phase 1)

Pre-registered grid, 150 optimizer steps × 8 tiles each (1,200 tiles, 0.19 epoch), holdout scored
at steps 75 and 150, rank 16, alpha 32, dropout 0.05, seed 0, code commit 86bb6d3. Best checkpoint
per run:

| Run | LoRA scope | Class weights | LR | Holdout Macro-F1 | Holdout NLL | Step | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b1 | decoder (342 linears) | none | 1e-4 | 0.504 | 0.993 | 75 | 16.1 GiB |
| **b2** | decoder (342 linears) | inverse sqrt | 1e-4 | **0.569** | **0.884** | 75 | 16.1 GiB |
| b3 | decoder (342 linears) | inverse sqrt | 2e-4 | 0.456 | 1.174 | 150 | 16.1 GiB |
| b4 | + vision projector (343) | inverse sqrt | 1e-4 | 0.508 | 0.996 | 150 | 16.1 GiB |
| b5 | + vision-tower linears (455) | inverse sqrt | 1e-4 | 0.564 | 0.931 | 150 | 16.7 GiB |

References on the same holdout: unadapted model 0.203 (predicts `no_flood` for every tile);
ResNet-18 trained on the same fit part 0.634.

Readings: class weighting is the clearest effect; 2e-4 is too high; adapting the projector or the
vision tower does not beat decoder-only adapters at this budget (one seed: differences below about
0.02 are not distinguishable).

An earlier series a1–a5 is excluded: class weighting was a no-op there (mean-reduced weighted
cross-entropy with one tile per backward pass) and a5 ran out of memory. See the spec's decision log.

## 4. Decision

- **Recipe:** b2 — LoRA on basal's own decoder target list (`basal.finetune.lora_targets`:
  attention and MLP projections of the language-model layers plus the per-layer-input gates and
  projections; 342 linear modules, 38.7 M trainable parameters), rank 16, alpha 32, dropout 0.05,
  inverse square-root class weights (mean 1 over the fit data), learning rate 1e-4.
- **Final run f1:** the same recipe for 600 steps × 8 tiles (0.75 epoch) with holdout checkpoints
  every 75 steps; the final adapter is the best holdout checkpoint among f1's checkpoints and b2's
  saved best, by the same rule (Macro-F1, ties by NLL).
- **Why decoder-only is acceptable for the later gates:** the vision tower and projector stay
  bit-identical to the pinned checkpoint, so Gate S2 quantization and Gate S4 edge export only see
  changed decoder weights.

## 5. Final run and merge

_Filled in from `artifacts/s1/` after f1 and the merge: training curve, chosen checkpoint, merge
parity, snapshot manifest, compute spent._
