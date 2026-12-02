# S3 — Calibration and the downlink triage frontier

Gate `S3` of [`docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md). Input: the saved option
logits of every S0–S2 row (`cal_fit` + `val_eval`, hashes recorded by the run that wrote them).
Output: per-row confidence recalibration and escalation thresholds fitted on `cal_fit` only, frozen
and committed **before** `val_eval` is scored once; then the `val_eval` table, figures and the
calibration/escalation ADR (`docs/adr/0005-calibration-and-escalation.md`).

Status: brief `eo-s3` approved 2026-12-02. Phases 1–2 ran under the draft brief and were re-checked
against the approved version, which did not change them.

## Pre-registration (fixed before any recalibrated `val_eval` number exists)

Everything in this section is fixed by this commit. A change after phase 3 starts is a deviation and
is logged as one.

### Policy and byte model (unchanged from S0)

A tile is escalated to `uncertain_downlink_raw` when its top (calibrated) probability is strictly
below τ; otherwise a predicted hazard class (`minor_flood`, `major_flood`) gives
`compact_hazard_alert` and `no_flood` gives `discard_nominal_or_cloud`. Byte model, taxonomy and
missed-hazard definition as in [`s0-dataset-and-baseline.md`](s0-dataset-and-baseline.md) §3. The
policy is not changed in S3.

### Rows

| Row | Source logits | Platform |
|---|---|---|
| `unadapted_bf16` | S0 zero-shot VLM, raw option logits | `rtx3090_server` |
| `cnn` | S0 ResNet-18 (trained on `train_adapt`) | `rtx3090_server` |
| `spectral` | S0 spectral logistic (trained on `train_adapt`) | `rtx3090_server` |
| `adapted_bf16` | S1 merged model, basal eager | `rtx3090_server` |
| `vllm_bf16` | S2 vLLM BF16 | `rtx3090_server` |
| `vllm_w4a16` | S2 vLLM GPTQ W4A16 (its fused-prep variant has identical logits, so it is one row) | `rtx3090_server` |
| `l4_eager_bf16` | S2 L4 basal eager BF16 | `colab_l4_sm89` |
| `l4_vllm_bf16` | S2 L4 vLLM BF16 | `colab_l4_sm89` |
| `l4_vllm_fp8` | S2 L4 vLLM native FP8 | `colab_l4_sm89` |

A Jetson row (Gate S4) is added later through the same frozen procedure.

### Recalibration (phase 1, `cal_fit` only)

0. **Centring**: each tile's option scores have their mean subtracted before any fit. vLLM rows
   store log-probabilities, which differ from eager logits by a per-tile constant; the softmax
   ignores it, vector scaling does not.
1. **Raw**: T = 1 (the S0–S2 treatment), kept as the "before" row.
2. **Temperature**: one scalar T per row, minimising `cal_fit` NLL (golden-section search over
   log T in [−3, 3]).
3. **Vector scaling** (per-class scale and bias, L2 = 1e-2 towards the identity) replaces the
   temperature for a row **only if both** hold on `cal_fit`: (a) after temperature scaling some
   class's mean predicted probability differs from its frequency by more than **0.02**, and (b)
   vector scaling has lower NLL than temperature in event-grouped 5-fold cross-validation on
   `cal_fit` (folds = whole flood events, fixed assignment, seed 0). Otherwise the row keeps the
   temperature.

The chosen method per row is the row's **recalibrated** variant.

### Escalation thresholds (phase 2, `cal_fit` only)

- Caps: **5% missed hazard (primary)**, 2% (secondary), 1% (reported for continuity with S0/S1).
- τ candidates: every distinct top-probability value on `cal_fit` (the S0 sweep grid).
- **Primary rule — Clopper–Pearson**: the largest-saving τ whose one-sided 95% Clopper–Pearson upper
  bound on the `cal_fit` missed-hazard rate is at most the cap. `cal_fit` has 319 hazard tiles, so
  this allows at most 9 missed at 5%, 2 at 2% and 0 at 1%.
- Secondary rules, reported beside it: **conformal** risk control ((k + 1) / (n + 1) ≤ cap; ≤ 15
  missed at 5%) and **empirical** (k / n ≤ cap; the S0/S1 rule).
- Thresholds are fitted for both the raw and the recalibrated variant of every row.

### Secondary policy: two thresholds (owner decision at approval, 2026-12-02)

Reported beside the primary S0 policy, never instead of it. Fitted on `cal_fit` and frozen in
`artifacts/s3/frozen_two_threshold.json` before phase 3, on each row's recalibrated probabilities
(and, for comparison, the raw ones), using the calibration maps already frozen in `frozen_fit.json`.

- P(flood) = P(`minor_flood`) + P(`major_flood`); P(clear) = P(`no_flood`).
- **Discard** when P(clear) ≥ τ_d; otherwise **alert** when P(flood) ≥ τ_a; otherwise **raw**.
  Byte model and missed-hazard definition unchanged; a false alert is a `no_flood` tile alerted.
- τ_d: the smallest candidate whose one-sided 95% Clopper–Pearson bound on the `cal_fit`
  missed-hazard rate is ≤ the cap (5% primary; 2% and 1% also reported).
- τ_a (given τ_d): the smallest candidate whose one-sided 95% Clopper–Pearson bound on the
  `cal_fit` false-alarm rate (among the 675 `no_flood` tiles) is ≤ **10%** (owner's choice).
- The 60% target is judged under the primary policy (pre-registered in S0/S3); the two-threshold
  result is reported as "60% under the secondary policy: met / missed" beside it.

### Phase 3 scoring (after approval)

- One read of `val_eval` per row and variant, with the frozen calibration and τ, through
  `eo_triage.eval.scoring` metrics: Macro-F1, hazard recall, missed-hazard rate, false-alarm rate,
  uniform / adaptive ECE, Brier, NLL, downlink saved; 1,000-resample tile-level and event-cluster
  95% CIs (seed 0); paired deltas against `adapted_bf16` (recalibrated).
- **ECE recovery (plan exit check)**: recalibrated `vllm_w4a16` and `l4_vllm_fp8` uniform ECE on
  `val_eval` within **+0.015** of recalibrated `adapted_bf16`.
- **Cap held**: a row holds a cap when its `val_eval` missed-hazard rate at the frozen primary τ is at
  most the cap.
- **60% target (plan exit check)**: met for a row when, at the primary cap (5%) and primary rule, its
  `val_eval` downlink saved is ≥ 60% and the cap is held. Judged for every row; the headline rows are
  recalibrated `adapted_bf16` and `vllm_w4a16`.

## Split use

- `cal_fit` (994 tiles, 22 events, 319 hazard tiles of which 9 `major_flood`): every fit and every
  method choice in this gate.
- `val_eval`: phases 1–2 do not open it. The frozen record stores the SHA-256 of each row's
  `val_eval` logits file (file bytes only, not parsed), so phase 3 provably scores the logits that
  existed at freeze time. Combined NumPy archives (S0 baselines) are read key by key, and only the
  `cal_fit_*` keys are loaded.
- `train_adapt`: not read.

## Phases

1. Recalibration fits per row → part of `artifacts/s3/frozen_fit.json`.
2. Thresholds per row, variant, cap and rule → same record; committed before phase 3.
3. One `val_eval` pass → `artifacts/s3/*_eval.json`, `artifacts/s3/table.json` (after approval).
4. Figures in `artifacts/s3/plots/`, ADR-0005, milestone report.

## Exit checks

- [x] `frozen_fit.json` committed (calibration per row, τ per row / variant / cap / rule) before any
      phase-3 read
- [x] `frozen_two_threshold.json` committed before any phase-3 read
- [x] `val_eval` table with CIs in `artifacts/s3/`
- [x] ECE recovery and cap checks stated as met / missed
- [x] 60% target stated as met / missed, with the best measured point and the reason
- [x] plots, ADR-0005, quality checks

## Decision log

- 2026-12-02 decision (provisional, draft brief eo-s3): S3 phases 1–2 start under the draft brief, as `planning/autonomy.yaml` allows (`continue_after_gate: true`, `max_gates_ahead: 1`, local CPU only, `val_eval_scoring: false`). Phase 3 waits for approval.
- 2026-12-02 decision (provisional, draft brief eo-s3): Primary threshold rule is the one-sided 95% Clopper–Pearson bound (the brief asks for "a conservative upper bound"); conformal and empirical rules are reported beside it so the cost of the guarantee is visible. Fixed before any recalibrated `val_eval` number.
- 2026-12-02 decision (provisional, draft brief eo-s3): The S0 escalation policy (top probability < τ) is kept. A hazard-probability policy (discard only when P(flood) is low) could save more volume but changes how false alerts are traded. Without a false-alarm cap, alerting liberally would meet the 60% target trivially, so a policy change is an owner question, not an S3 choice.
- 2026-12-02 decision (provisional, draft brief eo-s3): Vector scaling is adopted for a row only if temperature leaves a class bias above 0.02 on `cal_fit` and event-grouped cross-validation on `cal_fit` prefers it. (The brief allows a per-class correction only on measured bias; the cross-validation guards against fitting 6 parameters to 9 `major_flood` tiles.)
- 2026-12-02 decision (provisional, draft brief eo-s3): `vllm_w4a16_fused` is not a separate S3 row: its `cal_fit` and `val_eval` logits are identical to `vllm_w4a16` (S2, max difference 0.0).
- 2026-12-02 deviation (provisional, draft brief eo-s3): A dry run of the fit (scratch output, not committed) showed identical models getting different vector-scaling fits on the two engines (L4 eager bias [−0.01, 0.01, 0.00], L4 vLLM [0.46, 0.01, −0.47]): vLLM rows store log-probabilities, and vector scaling is not invariant to a per-tile constant. Logits are now centred per tile before every fit (pre-registration step 0); after centring both engines fit the same map. No `val_eval` was read; the dry run changed no other setting.
- 2026-12-02 finding (provisional, draft brief eo-s3): On `cal_fit`, recalibration barely moves the downlink curve. At the 5% cap (Clopper–Pearson) the escalation set is unchanged or nearly so (adapted BF16 raw 26.9% vs recalibrated 27.0% saved), because at τ ≈ 0.91–0.93 no flood tile is alerted: savings come only from discarding confident `no_flood` tiles, and the three-class top probability splits flood mass between minor and major. A binary flood/no-flood confidence with one τ does not change this (26.2% for W4A16).
- 2026-12-02 question: The 60% target looks unreachable under the pre-registered single-τ policy (≈27% saved on `cal_fit`; the empirical, unbounded rule gives ≈34%). An exploratory two-threshold policy on `cal_fit` only (discard when P(no_flood) ≥ τ_d under the 5% Clopper–Pearson missed cap; alert when P(flood) ≥ τ_a under a Clopper–Pearson false-alarm cap; otherwise raw) gives for adapted BF16: false-alarm cap 5% → 38.2% saved (3.6% false alerts); 10% → 45.7% (8.0%); 20% → 60.5% (17.3%). W4A16 within 1 pp. Adopting it changes the S0 policy and adds a false-alarm cap, so it needs the owner; it is not used in the frozen record.
- 2026-12-02 finding (provisional, draft brief eo-s3): Frozen fit committed (`artifacts/s3/frozen_fit.json`, run at clean commit 90af98a, commit 4e0ea58; `splits_read: ["cal_fit"]`, `val_eval_opened: false`). Every row met both vector-scaling conditions: all adapted rows under-predict `no_flood` by about 0.08 after temperature (the S1 class weights), and grouped-CV NLL prefers vector scaling (adapted BF16 0.512 vs 0.550). After centring, the adapted maps agree across engines and precisions (scale ≈ [1.02, 0.66, 0.97], bias ≈ [0.41, 0.28, −0.69]). Primary 5% Clopper–Pearson τ on `cal_fit`: 25.8–27.1% saved for every adapted row (CNN 5.1%, spectral 26.7%, unadapted 12.8%).
- 2026-12-02 decision (provisional, draft brief eo-s3): Phases 1–2 are complete; phase 3 (one `val_eval` pass) waits for the owner's approval of brief `eo-s3` and an answer on the two-threshold policy question above.
- 2026-12-02 decision (owner): Brief `eo-s3` approved unchanged. The owner added a secondary two-threshold policy (discard on P(clear), alert on P(flood)) with a 10% false-alarm cap, reported beside the primary S0 policy, and chose GPTQ W4A16 as the S4 Jetson candidate. The provisional phase 1–2 work was re-checked against the approved brief: unchanged, kept.
- 2026-12-02 finding: Two-threshold record frozen (`artifacts/s3/frozen_two_threshold.json`, run at clean commit 0f1740f, commit 2628a45; `cal_fit` only). Before fitting, the frozen calibration maps were re-applied to `cal_fit` and reproduced every recorded operating point exactly (0 mismatches). At the 5% missed cap and 10% false-alarm cap, `cal_fit` saving is 44–46% for every adapted row (false alerts 7.7–8.0%), against 26–27% under the primary policy. `val_eval` is scored next, once.
- 2026-12-02 deviation: The calibration/escalation ADR is ADR-0005, not ADR-0004: `AGENTS.md` (authoritative) reserves ADR-0004 for the S4 Jetson runtime, while the plan's S3 exit check also names ADR-0004. S3 misses are logged in ADR-0005.
- 2026-12-02 finding: Single `val_eval` pass (`artifacts/s3/s3_eval.json`, scored at clean commit c16ee6b with both frozen records committed; 18 row-variants; scorer refuses to run on uncommitted frozen records). Every missed-hazard cap (5%, 2%, 1%) held on `val_eval` for every row and both policies under the Clopper–Pearson rule; e.g. W4A16 recalibrated at 5%: 1.6% missed (event CI 0.3–5.2%). The 10% false-alarm cap held for every row (8.4–9.4%).
- 2026-12-02 finding: 60% target **missed** under both policies. Primary (S0) policy at 5%: 22.2–23.8% saved for every adapted row (W4A16 23.4%, event CI 19.3–31.4%). Owner's two-threshold policy (10% false alarms): 52.8–55.3% saved (adapted BF16 55.0% [50.9, 59.3], W4A16 55.0% [50.8, 59.9]); every event-level upper bound is below 60%. Reason: at a 5% bound on 319 `cal_fit` flood tiles the discard threshold is ≈0.93, so 77% of `val_eval` tiles are still escalated raw under the S0 policy and no flood tile is alerted; the two-threshold policy alerts 60% of flood tiles but still escalates 44%.
- 2026-12-02 finding: ECE recovery check **met**: recalibrated W4A16 0.029 and L4 FP8 0.038 vs recalibrated adapted BF16 0.034 (+0.015 margin). It was already met without recalibration (raw 0.032 / 0.030 vs 0.037).
- 2026-12-02 finding: The pre-registered recalibration (vector scaling, selected by the `cal_fit` rule for every row) **hurt** `val_eval` classification for every adapted row: adapted BF16 Macro-F1 0.671 → 0.645 and hazard recall 0.839 → 0.783 (raw minus recalibrated, event CI: +0.027 [+0.006, +0.082] and +0.057 [+0.038, +0.097]); ECE 0.037 → 0.034 and NLL 0.595 → 0.602, neither significant. Diagnosis: the per-class biases learned the `cal_fit` class mix (68% `no_flood`; the S1 class weights had shifted the model towards floods), but `val_eval` is 55% `no_flood`; the correction is a prior shift between splits, not a calibration error, and it does not transfer. Downlink is unaffected (the escalation sets at the frozen τ are almost unchanged). Temperature-only recalibration was not scored (not pre-registered); for S4 the raw scores plus `cal_fit` thresholds are the recommended policy input.
- 2026-12-02 finding: Baselines under the same frozen procedure (recalibrated, 5%): ResNet-18 8.0% (S0 policy) / 33.7% (two-threshold) saved; spectral 19.1% / 40.8%; unadapted VLM 8.9% / 21.4%. Every adapted VLM row saves more than every baseline under both policies.
- 2026-12-02 finding: Figures drawn (`artifacts/s3/plots/`, clean commit 08f9a8f) from the saved `val_eval` probabilities; the script checks the file hash and recomputes every plotted point against `s3_eval.json` (tolerance 1e-9). On the full saved-vs-missed curve, the adapted rows reach 60% saved only at 13.5–14.3% missed floods (ResNet-18: 16.2%).
