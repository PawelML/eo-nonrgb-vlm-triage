# Gate S1 evidence — LoRA-adapted basal-omni-1.0-mini on Sentinel-1 SAR

Generated JSON, never hand-edited. Platform for every measured row: `rtx3090_server` (RTX 3090,
SM 8.6). Same benchmark, lockfile, prompt, preprocessing, byte model and evaluator as Gate S0
(`eo_triage.eval.scoring`, which reproduces the S0 artifacts exactly). Recipe and hygiene:
[ADR-0002](../../docs/adr/0002-nonrgb-adaptation-recipe.md). Colab: 0 CCU spent.

| File | Content |
| --- | --- |
| `merge_parity.json` | fp32 LoRA merge, exported basal snapshot (own `SHA256SUMS`), Rule-2 logit parity on 64 `train_adapt` holdout tiles |
| `adapted_bf16_eval.json` | merged model, BF16 eager, raw option logits (T = 1): metrics on `cal_fit` and `val_eval`, downlink operating points, Rule-1 timing |
| `comparison.json` | paired bootstrap deltas on `val_eval`, adapted minus each S0 row (unadapted VLM, ResNet-18, spectral), tile-level and event-cluster |

## `val_eval` results (1,494 tiles, 672 hazard; 4 country groups, 11 events; read once)

| Row | Macro-F1 [event CI] | Hazard recall [event CI] | Recall no / minor / major | ECE (uniform) | Brier | NLL |
| --- | --- | --- | --- | --- | --- | --- |
| VLM zero-shot (S0), T = 1 | 0.297 [0.222, 0.324] | 0.058 [0.008, 0.081] | 0.979 / 0.034 / 0.067 | 0.234 | 0.601 | 0.959 |
| ResNet-18 (S0 pinned baseline) | 0.511 [0.372, 0.566] | 0.564 [0.306, 0.684] | 0.899 / 0.478 / 0.125 | 0.123 | 0.446 | 0.755 |
| Spectral logistic (S0) | 0.473 [0.372, 0.517] | 0.540 [0.322, 0.639] | 0.886 / 0.471 / 0.067 | 0.047 | 0.438 | 0.752 |
| **VLM + LoRA (S1), T = 1** | **0.671** [0.514, 0.712] | **0.839** [0.632, 0.912] | 0.758 / 0.730 / 0.567 | **0.037** | **0.357** | **0.595** |

Paired deltas, adapted minus ResNet-18 (event-cluster 95% CI): Macro-F1 +0.161 [+0.098, +0.213],
hazard recall +0.275 [+0.183, +0.371], ECE −0.086 [−0.171, −0.017], Brier −0.089 [−0.193, −0.023],
NLL −0.160 [−0.408, −0.034]. Adapted minus unadapted VLM: Macro-F1 +0.374 [+0.267, +0.426], hazard
recall +0.781 [+0.616, +0.845]. Every event-cluster interval excludes zero.

### Downlink operating points (τ chosen on `cal_fit`, applied unchanged to `val_eval`)

| Missed-hazard cap | Row | Downlink saved | Missed hazard | False alert | Cap held |
| --- | --- | --- | --- | --- | --- |
| 1% | ResNet-18 | 3.6% | 0.6% | 0.0% | yes |
| 1% | **VLM + LoRA** | 16.8% [12.6, 23.9] | 1.19% [0.25, 3.93] | 0.0% | **no (missed)** |
| 2% | ResNet-18 | 6.6% | 0.9% | 0.0% | yes |
| 2% | **VLM + LoRA** | **20.7%** [16.4, 28.5] | 1.49% [0.25, 5.07] | 0.0% | yes |
| 5% | ResNet-18 | 23.8% | 4.6% | 0.0% | yes |
| 5% | **VLM + LoRA** | **27.4%** [23.6, 35.3] | 2.38% [0.97, 6.50] | 0.0% | yes |

Brackets: event-cluster 95% CIs. The missed-hazard intervals reach above the caps: with 11 events
the cap holds on this split but is not established in general. Calibration and selective
escalation (toward the ≥ 60% saving target) are Gate S3 work.

## Read with care

- **Holdout and `val_eval` disagree on the order of VLM and CNN.** On the internal `train_adapt`
  holdout (1,132 tiles, other countries) the chosen checkpoint scores Macro-F1 0.571 against the
  ResNet-18's 0.634; on `val_eval` it scores 0.671 against 0.511. `val_eval` is narrow (Australia,
  Croatia, Greece, Madagascar; 11 events), so "the adapted VLM beats the CNN" holds on this
  benchmark's test split, with event-level CIs, and is not a general claim.
- **`cal_fit` is the weak split for major floods:** 9 `major_flood` tiles, recall 0.111 there.
  Thresholds fitted on `cal_fit` inherit that.
- **No radiometric ablation was run.** The fixed physical dB false-colour composite was kept, so the
  gain is attributed to weight adaptation only; the plan's band-mapping question is open.

## Merge and export parity (Rule 2, 64 holdout tiles)

| Comparison | max abs Δlogit | RMSE | mean KL | argmax flips |
| --- | --- | --- | --- | --- |
| adapter attached vs. merged (training forward) | 0.050 | 0.019 | 1.0e-4 | 1 / 64 (near-tie; BF16 rounding of merged weights) |
| merged training forward vs. merged served path | 0.049 | 0.013 | 3.5e-5 | 0 / 64 |
| merged served vs. exported snapshot reloaded | 0.0 | 0.0 | 0.0 | 0 / 64 |

## Timing (Rule 1: 20 warm-up + 200 timed, synchronised, batch 1)

| Row | Scope | p50 / p95 / p99 ms | tiles/s | Peak VRAM |
| --- | --- | --- | --- | --- |
| VLM + LoRA merged, BF16 eager | linear tile → false colour → PNG → processor → forward → readout | 196.2 / 199.9 / 203.0 | 5.08 | 15.5 GiB |

Same architecture and engine as the S0 row (195.4 / 199.0 / 200.7 ms): merging adds no cost.

## Reproduce

```bash
# ablation (b1-b5) and final run (f1); recipe and checkpoint chosen on the train_adapt holdout
uv run --extra server python benchmarks/scripts/train_lora.py --model <snapshot> --root <root>/eo-triage-v1 \
    --run-name f1 --scope decoder --class-weights inv_sqrt --lr 1e-4 --steps 600 --accum 8 --eval-every 75
uv run --extra server python benchmarks/scripts/merge_lora.py --model <snapshot> --root <root>/eo-triage-v1 \
    --run-dir <build>/s1/runs/f1 --out <models>/eo-s1-lora-f1
uv run --extra server python benchmarks/scripts/run_vlm_zero_shot.py --model <models>/eo-s1-lora-f1 \
    --root <root>/eo-triage-v1 --adapted-from artifacts/s1/merge_parity.json --out-dir <build>/s1/vlm
uv run python benchmarks/scripts/score_s1.py
```
