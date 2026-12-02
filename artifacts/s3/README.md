# Gate S3 evidence — calibration and downlink triage policy

Generated JSON, never hand-edited. Calibration maps and thresholds were fitted on `cal_fit` only and
committed before `val_eval` was opened; `val_eval` was then scored once, at a clean commit, for
every row from S0–S2. Same benchmark, lockfile, byte model and evaluator
(`eo_triage.eval.scoring`) as S0–S2; no GPU and no Colab units were used (logits come from the
earlier gates). Decisions: [ADR-0005](../../docs/adr/0005-calibration-and-escalation.md); full log:
[`docs/specs/s3-calibration.md`](../../docs/specs/s3-calibration.md).

| File | Content |
| --- | --- |
| `frozen_fit.json` | per row: temperature, class bias, event-grouped CV choice of vector scaling, and the single-threshold τ for each rule (Clopper–Pearson, conformal, empirical) and cap (5%, 2%, 1%), with `cal_fit` operating points; `val_eval` not opened |
| `frozen_two_threshold.json` | per row, variant and cap: the owner's two-threshold policy (discard τ_d, alert τ_a under a 10% false-alarm bound), `cal_fit` only |
| `s3_eval.json` | the single `val_eval` pass: metrics, tile-level and event-cluster bootstrap CIs (1,000 resamples), both policies at every frozen threshold, paired deltas against recalibrated adapted BF16, and the pre-registered checks |
| `plots/` | figures drawn from the saved `val_eval` probabilities (hash-checked), not from the logits |

## `val_eval` results (1,494 tiles; caps at 5%, thresholds from `cal_fit`)

Macro-F1 and ECE are shown raw / recalibrated; the downlink columns use the recalibrated variant.

| Row | Logits from | Macro-F1 | ECE (uniform) | NLL | S0 policy: saved / missed | Two thresholds: saved / missed / false alarms |
| --- | --- | --- | --- | --- | --- | --- |
| Unadapted BF16 | `rtx3090_server` | 0.297 / 0.308 | 0.234 / 0.125 | 0.858 | 8.9% / 2.4% | 21.4% / 2.4% / 5.2% |
| ResNet-18 | `rtx3090_server` | 0.511 / 0.538 | 0.123 / 0.056 | 0.696 | 8.0% / 0.7% | 33.7% / 0.7% / 6.4% |
| Spectral logistic | `rtx3090_server` | 0.473 / 0.442 | 0.047 / 0.042 | 0.760 | 19.1% / 3.3% | 40.8% / 3.3% / 6.4% |
| Adapted BF16 (S1) | `rtx3090_server` | 0.671 / 0.645 | 0.037 / 0.034 | 0.602 | 23.4% / 1.8% | 55.0% / 1.8% / 9.2% |
| vLLM BF16 | `rtx3090_server` | 0.673 / 0.637 | 0.036 / 0.038 | 0.602 | 23.4% / 1.8% | 54.6% / 1.8% / 9.4% |
| vLLM GPTQ W4A16 | `rtx3090_server` | 0.673 / 0.639 | 0.032 / 0.029 | 0.601 | 23.4% / 1.6% | 55.0% / 1.6% / 9.4% |
| Eager BF16 | `colab_l4_sm89` | 0.672 / 0.641 | 0.034 / 0.030 | 0.602 | 23.4% / 1.8% | 55.3% / 1.8% / 9.4% |
| vLLM BF16 | `colab_l4_sm89` | 0.673 / 0.638 | 0.033 / 0.031 | 0.602 | 23.8% / 1.8% | 54.5% / 1.8% / 9.0% |
| vLLM FP8 (native) | `colab_l4_sm89` | 0.674 / 0.644 | 0.030 / 0.038 | 0.600 | 22.2% / 1.6% | 52.8% / 1.6% / 8.9% |

- **Caps:** every missed-flood cap (5%, 2%, 1%) and the 10% false-alarm cap held on `val_eval` for
  every row and both variants under the Clopper–Pearson rule (false alarms at most 9.4%).
- **ECE recovery (met):** recalibrated W4A16 0.029 and FP8 0.038 vs adapted BF16 0.034 (+0.015).
- **60% target (missed):** best point 55.3%; W4A16 two thresholds 55.0% (event CI 50.8–59.9%).
- **Recalibration:** vector scaling, chosen on `cal_fit` by the pre-registered rule, lowered
  Macro-F1 and hazard recall on `val_eval` for every adapted row (a class-mix shift between
  splits); the raw scores are the better deployment input. See ADR-0005 §3.

## Figures (`plots/`, drawn at commit 08f9a8f from the hash-checked probabilities)

- `pareto_val_eval.png`: saved vs missed floods for six rows, with both frozen 5% operating points.
  Under the S0 policy, the adapted curves reach 60% saved only beyond 13.5–14.3% missed floods.
- `reliability_val_eval.png`: raw vs recalibrated reliability for adapted BF16, W4A16 and FP8.
- `escalation_val_eval.png`: per true class, tiles discarded / alerted / sent raw at both frozen
  5% points. Under the S0 policy no flood tile is alerted; with two thresholds, 103–105 of 120
  major-flood tiles are.
