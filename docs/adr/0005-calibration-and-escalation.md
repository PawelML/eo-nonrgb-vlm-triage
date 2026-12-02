# ADR-0005 — Confidence calibration and downlink escalation policy

**Status:** Accepted for Gate S3 (2026-12-02). Methods, caps and thresholds were fitted on `cal_fit`
only and committed (`artifacts/s3/frozen_fit.json`, `frozen_two_threshold.json`) before the single
`val_eval` pass (`artifacts/s3/s3_eval.json`). Spec and decision log:
[`docs/specs/s3-calibration.md`](../specs/s3-calibration.md). (ADR-0004 is reserved for the S4
Jetson runtime.)

## 1. Threshold rule: one-sided 95% Clopper–Pearson bound

- τ is the largest-saving threshold whose Clopper–Pearson upper bound on the `cal_fit` missed-flood
  rate (319 flood tiles) is at most the cap. Empirical and conformal rules are recorded beside it.
- **Result:** every cap (5%, 2%, 1%) held on `val_eval` for every row and both policies. The
  empirical rule (S0/S1) also held at 5% but missed 1% in S1; the bound costs about 4 points of
  saving at 5% (adapted BF16 27.2% empirical vs 23.4% bounded on `val_eval`).
- **Decision:** keep Clopper–Pearson for every later row, including the Jetson row.

## 2. Policy: the S0 rule stays primary; two thresholds are the owner's secondary policy

| Recalibrated, `val_eval`, 5% cap | Saved (event CI) | Missed | False alerts | Floods alerted |
| --- | --- | --- | --- | --- |
| Adapted BF16, S0 policy | 23.4% [19.3, 31.6] | 1.8% | 0.0% | 0% |
| Adapted BF16, two thresholds | 55.0% [50.9, 59.3] | 1.8% | 9.2% | 60% |
| W4A16, S0 policy | 23.4% [19.3, 31.4] | 1.6% | 0.0% | 0% |
| W4A16, two thresholds | 55.0% [50.8, 59.9] | 1.6% | 9.4% | 60% |
| L4 FP8, two thresholds | 52.8% [48.9, 57.6] | 1.6% | 8.9% | 58% |
| ResNet-18, two thresholds | 33.7% [22.7, 38.5] | 0.7% | 6.4% | — |

- Under the S0 rule (top three-class probability < τ → raw), τ ≈ 0.93 and no flood tile ever clears
  it: savings come only from discarding confident clear tiles, and 77% of tiles go down raw.
- The two-threshold policy (discard when P(clear) ≥ τ_d, alert when P(flood) ≥ τ_a, else raw; τ_a
  under a 10% false-alarm bound) was added by the owner at approval and frozen before `val_eval`.
- **The 60% target is missed under both policies**; the best measured point is 55.3% (L4 eager,
  two thresholds) and no event-level upper bound reaches 60%.
- **Decision:** later rows (including S4) are scored under both policies; the two-threshold policy
  is the recommended operating mode for a deployment that accepts about 10% false alerts.

## 3. Recalibration: vector scaling was selected by the pre-registered rule and did not transfer

- Temperature T is 0.99–1.04 for every adapted row (S1 left the scores close to calibrated in
  scale). After temperature, `cal_fit` shows a class bias (`no_flood` under-predicted by 0.08, from
  the S1 class weights), and event-grouped cross-validation preferred vector scaling, so the rule
  selected it for every row.
- On `val_eval` it lowered adapted BF16 Macro-F1 from 0.671 to 0.645 and hazard recall from 0.839
  to 0.783 (both event CIs exclude zero); ECE and NLL did not change significantly. The bias it
  learned is the `cal_fit` class mix (68% clear and 0.9% major flood, vs 55% and 8.0% in
  `val_eval`): a prior shift between splits, not a calibration error.
- **ECE recovery check met** (recalibrated W4A16 0.029, L4 FP8 0.038 vs adapted BF16 0.034, margin
  +0.015); it was already met by the raw scores (0.032 / 0.030 vs 0.037).
- **Recommendation for S4 (owner approves in the S4 brief):** report later rows on both frozen
  variants as here, and treat the raw option scores (centred, T = 1) with `cal_fit` thresholds as
  the deployment input; per-class corrections need a split whose class mix matches deployment.
  Downlink results barely depend on this choice.

## 4. Precision does not change the triage result

At the frozen 5% thresholds, W4A16 and FP8 match adapted BF16 within about 2 points of saving under
both policies, and hold every cap. The W4A16 model remains the S4 candidate (owner decision).

## Consequences

- S4 appends a `jetson_edge_verified` row with `cal_fit` + `val_eval` logits through the same frozen
  procedure (`fit_s3.py`, then `score_s3.py`), without changing caps or rules.
- The 60% target stays missed unless the model's flood confidence improves (training) or the
  operating constraints change (caps, false-alarm budget); either needs an owner decision.
