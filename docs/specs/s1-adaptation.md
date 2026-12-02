# Gate S1 specification — non-RGB adaptation of basal-omni-1.0-mini (`train_adapt` only)

Contract for Gate `S1`. Inputs are frozen by Gate `S0`: benchmark `eo-triage-v1`
(`benchmarks/frozen/eo-triage-v1.lock.json`), preprocessing contract, prompt `triage-prompt-v1`,
backbone pin (ADR-0001), evaluator (`score_s0.py`). Nothing here may change them.

## 1. Data hygiene

- **Training:** `train_adapt` only, split into `fit` and an internal `holdout` of whole country
  groups by `eo_triage.baseline.data.internal_holdout` (salt `eo-triage-v1-internal`, 15%) — the
  same holdout the S0 ResNet-18 used for epoch selection, so every trained row is selected the same
  way. Fit: 6,392 tiles; holdout: 1,132 tiles (494 / 449 / 189 by class).
- **Selection:** every recipe choice and checkpoint choice uses the holdout only (Macro-F1, ties
  broken by holdout NLL).
- **`cal_fit`:** read once by the final model to dump logits for Gate S3; never used to choose.
- **`val_eval`:** scored once, after the recipe and checkpoint are frozen and committed.

## 2. Objective and training loop (matches inference)

- One prompt per tile, exactly the served request (`basal_runner.request_body`, same image
  encoding through the eager backend's processor, same prefill `{"answer": "`).
- Loss: cross-entropy over the three option-code logits at the answer position, read with basal's
  `CodeReadout` in fp32 — the quantity the served model's decision is read from.
- BF16 weights, LoRA in BF16 under autocast, AdamW, linear warm-up then cosine decay, gradient
  clipping 1.0, effective batch by gradient accumulation (the RTX 3090 fits batch 1: 19.8 GiB peak
  in the S0 smoke).
- Augmentation: random flips / 90° rotations of the linear tile before false colour (labels are
  invariant), as for the ResNet-18.

## 3. Ablation (phase 1, holdout only)

Short runs, same step budget each; at most one alternative radar colour mapping (none was run,
see the decision log).

| Axis | Values |
| --- | --- |
| LoRA scope | decoder linears (basal's `lora_targets`) / + vision projector (`embed_vision.embedding_projection`) / + vision-tower linears |
| Class weighting | none / inverse square-root frequency |
| Learning rate | 1e-4 / 2e-4 |

Rank 16, alpha 32, dropout 0.05 unless the ablation shows a reason to change.

## 4. Merge and parity (phase 2)

- Merge in fp32 (`W + scale · B A` computed in fp32, rounded to BF16 once), save a full basal
  snapshot (side files copied from the base by `basal.finetune.copy_side_files`, new `basal.json`
  with a `finetuned` block, uncalibrated `CALIBRATION.json`, own `SHA256SUMS`).
- Parity on holdout tiles: adapter-attached vs. merged (training forward) and merged training
  forward vs. merged served path: max |Δlogit|, RMSE, KL, argmax flips (Rule 2).

## 5. Exit criteria (Gate S1)

- [x] ADR-0002 records the ablation table, the chosen recipe, the training curve, hygiene proof
  (splits read by each step) and compute spent.
- [x] Merged BF16 snapshot with SHA-256 manifest; parity report in `artifacts/s1/`.
- [x] `artifacts/s1/`: merged model's `cal_fit` and `val_eval` logits scored with the S0 evaluator
  beside the unadapted VLM and both baselines, paired tile-level and event-cluster bootstrap 95%
  CIs, Rule-1 timing, `rtx3090_server` provenance from a clean commit.
- [x] Quality gates pass; Colab spend logged (target 0) with `Active assignments: 0`.

## Decision log

- 2026-12-02 decision: S1 trains on the local RTX 3090 (approved brief `eo-s1`), Colab A100 only
  as fallback. (S0 smoke: 19.8 GiB peak at batch 1, ~0.4 s per step)
- 2026-12-02 decision: internal holdout reuses the S0 baseline's country holdout so the VLM and
  ResNet-18 are selected on identical data. (like-for-like, Rule 5)
- 2026-12-02 finding: rank 16 with the vision-tower scope runs out of memory on the 24 GB RTX 3090 without gradient checkpointing; with non-reentrant checkpointing it peaks at 16.8 GiB (455 target modules, 43.2 M trainable parameters) and gradients reach decoder, projector and vision-tower adapters. Checkpointing is on for every run so the recipes compare on the same footing.
- 2026-12-02 decision: phase-1 ablation is a fixed grid fixed before any result: a1 decoder/none/1e-4, a2 decoder/inv_sqrt/1e-4, a3 decoder/inv_sqrt/2e-4, a4 decoder+projector/inv_sqrt/1e-4, a5 decoder+projector+vision/inv_sqrt/1e-4; rank 16, alpha 32, dropout 0.05, 150 steps x 8 tiles (1,200 tiles, ~0.19 epoch), holdout scored at steps 75 and 150. No alternative colour mapping (the fixed physical dB composite is kept; the budget goes to the adaptation axes). Selection: best holdout Macro-F1, ties by NLL.
- 2026-12-02 deviation: ablation run a1 started at commit 37f4ac8 but `train_lora.py` then read the commit at the end of the run, so a1's `run.json` names the next commit (same training code; that commit only adds the shared evaluator module, the merge/scoring scripts and reads the commit at start). Runs a2 onward record the commit they start from. (provenance honesty)
- 2026-12-02 decision: the S0 evaluator moves unchanged into `eo_triage.eval.scoring` so S1 scores with the same code; re-scoring S0 with it reproduces all three S0 artifacts byte-for-byte apart from `git_commit` / `scoring_command`. (Rule 5)
- 2026-12-02 finding: ablation series a1–a5 is invalid as a recipe comparison and is not used for selection. (1) `F.cross_entropy(weight=w)` with mean reduction divides by the target's weight, so with one tile per backward pass class weighting was a no-op: a1 and a2 are bit-identical (which also shows the loop is deterministic). (2) `model.train()` was first called after the first holdout checkpoint; `get_peft_model` leaves the base layers in eval mode (only the new LoRA modules, dropout included, are in train mode), so gradient checkpointing was off for steps 1–75. This raised peak memory to 20.3 GiB and made a5 (vision scope) run out of memory; it did not change numerics (b1 on the fixed code reproduces a1 bit-for-bit, probe-verified 2026-12-02). Holdout read-outs of a1/a3/a4 (Macro-F1 0.49–0.53 vs. 0.20 unadapted) are kept in the build folder as a record only.
- 2026-12-02 decision: fix both (explicit per-tile weight `w[y] * CE`, unit-tested; train mode before the loop) and rerun the same pre-registered grid as b1–b5 on the fixed code. (the grid is unchanged; only the bugs are fixed)
- 2026-12-02 finding: fixed grid b1–b5 (commit 86bb6d3), best holdout checkpoint per run (Macro-F1 / NLL / step): b1 decoder, unweighted, 1e-4: 0.504 / 0.993 / 75; b2 decoder, inv_sqrt, 1e-4: 0.569 / 0.884 / 75; b3 decoder, inv_sqrt, 2e-4: 0.456 / 1.174 / 150; b4 +projector: 0.508 / 0.996 / 150; b5 +vision tower: 0.564 / 0.931 / 150. Unadapted model on the same holdout: 0.203 (predicts no_flood for every tile); ResNet-18: 0.634. Class weighting is the clearest effect (+0.065, b2 vs b1); 2e-4 is worse; adding the projector or vision tower is not better than decoder-only at this budget. Single seed, so differences under ~0.02 are not distinguishable.
- 2026-12-02 decision: recipe = b2 (decoder scope, inverse-sqrt class weights, lr 1e-4, rank 16, alpha 32, dropout 0.05) by the pre-registered rule. Phase 2 run f1: same recipe, 600 steps x 8 tiles (4,800 tiles, 0.75 epoch), warm-up 20, cosine, holdout every 75 steps; the final adapter is the best holdout checkpoint among f1's checkpoints and b2's saved best (all chosen on the same holdout by the same rule). (b2 peaked at step 75 of a 150-step cosine, so a longer schedule with checkpoint selection tests whether more data helps without risking a worse final model)
- 2026-12-02 finding: f1 (commit a18bb1c, 600 steps, 89.8 min, 16.1 GiB) holdout Macro-F1 by checkpoint (steps 75…600): 0.564, 0.536, 0.503, 0.518, 0.571, 0.508, 0.522, 0.523. The curve is flat within noise after the first ~600 tiles; more data at this rank and learning rate did not clearly help, and no checkpoint reaches the ResNet-18's 0.634 on the same holdout.
- 2026-12-02 decision: final adapter = f1 step 375 (holdout Macro-F1 0.571, NLL 0.905) over b2 step 75 (0.569, 0.884) by the pre-registered rule (Macro-F1 first). The two are indistinguishable at this holdout size; the rule is applied as written.
- 2026-12-02 finding: merge of f1 step 375 (commit bb71751): exported snapshot reloads bit-identical; adapter vs. merged max |Δlogit| 0.050 with 1 near-tie flip in 64 probe tiles (BF16 rounding), merged training forward vs. served 0.049, no flips.
- 2026-12-02 finding: merged model scored once on `cal_fit` and `val_eval` (commit 214902e). `val_eval` Macro-F1 0.671 [event CI 0.514, 0.712] vs. ResNet-18 0.511 and unadapted 0.297; hazard recall 0.839; ECE 0.037. Downlink with τ from `cal_fit`: 27.4% saved at 2.4% missed (5% cap, held), 20.7% at 1.5% (2% cap, held), 16.8% at 1.19% (1% cap, missed). Holdout and `val_eval` disagree on VLM vs. CNN order (holdout 0.571 vs. 0.634); `val_eval` is narrow, so the win is reported as benchmark-specific.
- 2026-12-02 finding: Gate S1 closed. Colab 0 CCU, balance 200.00, `Active assignments: 0`.
- 2026-12-02 deviation: correction to the b1–b5 entry above: the unadapted holdout figure 0.203 came from the 16-tile smoke subset, not the full holdout. Measured on all 1,132 holdout tiles (run `base_holdout`, commit 1bb915d, `train_adapt` only): Macro-F1 0.222, NLL 1.295, hazard recall 0.028, 97% of tiles labelled `no_flood`. No decision depended on it.
