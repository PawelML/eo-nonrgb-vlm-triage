# Gate S0 evidence — frozen benchmark and honest baselines

Generated JSON, never hand-edited. Platform for every measured row: `rtx3090_server` (RTX 3090,
SM 8.6). Benchmark: `eo-triage-v1` (MMFlood Sentinel-1 VV/VH, lockfile
`benchmarks/frozen/eo-triage-v1.lock.json`). Bootstrap: 1,000 resamples, seed 0, 95% percentile
intervals, both tile-level (`ci95`) and event-cluster (`ci95_event_cluster`, whole flood events
resampled; `val_eval` has only 11 events, so these are the honest ones).

| File | Content |
| --- | --- |
| `unadapted_bf16_eval.json` | basal-omni-1.0-mini zero-shot, BF16 eager, raw option logits (T = 1) and the checkpoint's stock temperature; Rule-1 timing |
| `non_vlm_baseline_eval.json` | ResNet-18 (from scratch, pinned) and spectral logistic rule, both trained on `train_adapt` only; training log and Rule-1 timing |
| `comparison.json` | paired bootstrap deltas (VLM raw minus each baseline) on `val_eval` |
| `lora_feasibility.json` | S1 feasibility smoke: image-aware LoRA on `train_adapt` tiles, merge and train/serve logit parity |

## `val_eval` results (1,494 tiles, 672 hazard; 4 country groups, 11 events)

| Row | Macro-F1 [event CI] | Hazard recall [event CI] | ECE (uniform) | Brier | NLL | Downlink saved at 5% missed-hazard cap (τ from `cal_fit`) | Missed on `val_eval` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VLM zero-shot, T = 1 | 0.297 [0.222, 0.324] | 0.058 [0.008, 0.081] | 0.234 | 0.601 | 0.959 | 10.2% | 3.3% |
| VLM zero-shot, stock T | 0.297 [0.222, 0.324] | 0.058 [0.008, 0.081] | 0.200 | 0.576 | 0.918 | 10.0% | 3.0% |
| **ResNet-18 (pinned baseline)** | **0.511** [0.372, 0.566] | **0.564** [0.306, 0.684] | 0.123 | 0.446 | 0.755 | **23.8%** | 4.6% |
| Spectral logistic | 0.473 [0.372, 0.517] | 0.540 [0.322, 0.639] | **0.047** | **0.438** | **0.752** | 22.1% | 4.5% |

Paired deltas, VLM minus ResNet-18 (event-cluster 95% CI): Macro-F1 −0.214 [−0.254, −0.142],
ECE +0.111 [+0.039, +0.142], Brier +0.154 [+0.082, +0.197], NLL +0.204 [−0.019, +0.302].

The unadapted VLM labels 98% of tiles `no_flood` (confusion matrix in the JSON): it does not see
SAR flood water. Hypothesis H1 (non-RGB failure) holds on every metric except NLL, whose
event-level interval touches zero.

**Threshold transfer:** τ is chosen on `cal_fit` at missed-hazard caps of 1%, 2% and 5% and applied
unchanged to `val_eval`. The cap did not hold on `val_eval` for the VLM at 2% (2.4% missed) and
for the spectral rule at 1% (1.2% missed); reported as measured. Calibration and escalation are
Gate S3 work.

## Timing (Rule 1: 20 warm-up + 200 timed, synchronised, batch 1)

| Row | Scope | p50 / p95 / p99 ms | tiles/s | Peak VRAM |
| --- | --- | --- | --- | --- |
| VLM BF16 eager | linear tile → false colour → PNG → processor → forward → readout | 195.4 / 199.0 / 200.7 | 5.10 | 15.5 GiB |
| ResNet-18 FP32 | model only (CUDA events) | 1.37 p50 | — | — |
| ResNet-18 FP32 | end to end from linear tile | 2.61 p50 | — | — |

## LoRA feasibility (S1 readiness)

Rank 8 on the 342 text-decoder linear layers (basal's target list; 19.3 M trainable parameters), 40 steps at batch 1 on
`train_adapt` tiles: peak 19.8 GiB on the RTX 3090. Logit parity on 16 `train_adapt` probe tiles,
no argmax flips anywhere: served vs. training forward (base) max |Δ| 0.038; adapter-attached vs.
merged 0.214 (BF16 merge rounding at logit scale ~29); merged training forward vs. merged served
0.057. The loss drop in this smoke is not evidence of adaptation quality.

## Reproduce

```bash
uv run --extra data python benchmarks/scripts/build_dataset.py --root /data/eo-nonrgb-vlm-triage/datasets/mmflood
uv run --extra server python benchmarks/scripts/train_baselines.py --root <root>/eo-triage-v1
uv run --extra server python benchmarks/scripts/run_vlm_zero_shot.py --model <snapshot> --root <root>/eo-triage-v1
uv run --extra server python benchmarks/scripts/lora_feasibility.py --model <snapshot> --root <root>/eo-triage-v1
uv run python benchmarks/scripts/score_s0.py
```
