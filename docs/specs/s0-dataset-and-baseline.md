# Spec S0 — Modality/Dataset Freeze, Model Pin & Unadapted Baselines

**Status:** ready for implementation after owner approval of Plan Brief `eo-s0` (2026-12-01)  
**Parent:** [`docs/roadmap.md`](../roadmap.md) Gate `S0`; [`docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) Section 2.  
**Primary Platforms:** `rtx3090_server` (baselines, dev, CPU tests); optional `colab_l4_sm89` smoke check (hard cap ≤ 15 CCU).

---

## 1. Objective

Establish a leak-free, scientifically honest measurement foundation before spending `A100` training compute:

1. Select and verify one primary permissive civilian **non-RGB EO dataset** and freeze three strictly disjoint geographic/scene-grouped splits (`train_adapt`, `cal_fit`, `val_eval`).
2. Select and pin the primary **single-pass VLM / typed-decision backbone** (and exact HF revision / licence) plus one lightweight **non-VLM sanity baseline** in `docs/adr/0001-modality-dataset-and-model-pin.md`.
3. Implement and unit-test the **Calibration & Downlink Pareto Evaluator** (including exact downlink byte accounting and paired bootstrap 95% CIs).
4. Record golden unadapted `BF16` VLM logits + Rule-1 timing and the trained non-VLM baseline on `val_eval`.

---

## 2. Part A — Modality, Dataset & Model Reconnaissance (`ADR-0001`)

The implementing agent has full discretion to evaluate candidates and pick the cleanest primary stack, provided every requirement below holds:

### Dataset Requirements
- **Modality:** Genuine non-RGB EO sensor data (Thermal IR / SWIR wildfire + cloud triage OR Sentinel-1 SAR hazard triage). Natural RGB-only datasets are out of scope.
- **Licence:** Permissive open civilian licence (CC0, CC-BY, MIT, Apache-2.0, Copernicus/Sentinel open, NASA/USGS public domain). Record exact URL, version, and licence in `benchmarks/PROVENANCE.md`.
- **Reproducible download:** Fully scripted download/preparation (`benchmarks/scripts/build_dataset.py`) with zero manual web login or CAPTCHA.
- **Closed triage taxonomy:** Map ground-truth labels cleanly to a closed single-pass decision set of **3 to 6 classes** that cleanly separates:
  - **Nominal / Cloud-occluded** (eligible for on-board `discard_nominal_or_cloud`),
  - **Actionable Hazard class(es)** (eligible for `compact_hazard_alert`, e.g., active wildfire/thermal anomaly, flood extent, maritime vessel/oil slick),
  - Plus runtime escalation **`uncertain_downlink_raw`** triggered by calibrated confidence `< τ` (not a separate ground-truth label — it is the selective-prediction safety action!).
- **Informative difficulty & prevalence:** Hazard prevalence should be realistic and non-degenerate (target ~10%–40% positive hazard tiles in `val_eval`, with ≥ 100 positive hazard tiles in `val_eval` so missed-hazard CIs are meaningful).

### Three-Split Zero-Leakage Contract (Hard Invariant)
Group all tiles by **geographic scene / event / satellite granule ID** (`scene_group_id`) *before* partitioning into:
- `train_adapt`: training pool for Gate `S1` (`LoRA`/`QLoRA`) and the non-VLM baseline (target ≥ 1,500 tiles if dataset size allows, or document exact dataset size).
- `cal_fit`: **≥ 400 tiles** — strictly for quantization calibration (`S2`) and temperature/escalation threshold fitting (`S3`/`S4`).
- `val_eval`: **≥ 600 tiles** — strictly read-only evaluation split.

Enforce via automated test (`tests/test_split_integrity.py`) and SHA-256 lockfile (`benchmarks/frozen/eo-triage-v1.lock.json`):
1. Zero shared `sample_id` across any pair of splits.
2. Zero shared `file_sha256` across any pair of splits.
3. Zero shared `scene_group_id` across any pair of splits.

### Model Backbone & Non-VLM Baseline Pin (`ADR-0001`)
- Evaluate **`basal-omni-mini` (Gemma 4 E4B)** as the primary candidate (verifying LoRA-trainability, clean lossless LoRA merge to `BF16`, `vLLM`/FP8 compatibility, and Jetson `INT4` feasibility).
- If a verified technical blocker makes `basal-omni-mini` unsuitable for end-to-end `A100 LoRA → L4 FP8 → Jetson INT4`, pivot to a compact Apache-2.0 VLM (e.g., `Qwen2.5-VL-3B-Instruct` or `Qwen3-VL-4B`) operated in **strict single-pass closed-option logit extraction mode** (no autoregressive decode), and record the rationale in `ADR-0001`.
- Pin one lightweight **non-VLM baseline** (e.g., `ResNet-18` / `ConvNeXt-Tiny` / simple spectral-index + logistic classifier) trained strictly on `train_adapt` using the exact same raw non-RGB bands and evaluated with the exact same evaluator.

---

## 3. Part B — Calibration & Downlink Pareto Evaluator

### Downlink Byte-Accounting Model (Fixed Before Reading `val_eval`)
For every tile $i \in \{1,\dots,N\}$ with raw multi-band payload size $B_{\text{raw}}$ (actual lossless/compressed tile byte size recorded per sample, or fixed nominal multi-band tile size documented in `ADR-0001`), triage action $a_i \in \{\text{discard}, \text{compact\_alert}, \text{downlink\_raw}\}$ transmits:
- `discard_nominal_or_cloud`: $B_{\text{discard}} = 64\text{ bytes}$ (tile ID + timestamp + status telemetry)
- `compact_hazard_alert`: $B_{\text{alert}} = 4{,}096\text{ bytes}$ (structured GeoJSON/telemetry alert + confidence + compact metadata; adjust only if documented in `ADR-0001` before `val_eval` scoring)
- `uncertain_downlink_raw`: $B_{\text{raw}}$ (full raw non-RGB tile bytes)

Then for any confidence threshold $\tau \in [0, 1]$ (tiles with top calibrated confidence $c_i < \tau$ are escalated to `uncertain_downlink_raw`):
- **Downlink Volume Saved (%):**
  $$\text{DownlinkSaved}(\tau) = 1 - \frac{\sum_{i=1}^{N} B(a_i(\tau))}{\sum_{i=1}^{N} B_{\text{raw}, i}}$$
- **Missed-Hazard Rate (Safety Risk):** fraction of ground-truth hazard tiles that were *neither* flagged as `compact_hazard_alert` *nor* safely escalated to `uncertain_downlink_raw` (i.e., silently dropped into `discard_nominal_or_cloud`!):
  $$\text{MissedHazard}(\tau) = \frac{|\{i \in \mathcal{H} : a_i(\tau) = \text{discard}\}|}{|\mathcal{H}|}$$
- **False-Alert Rate (Operational Noise):** fraction of ground-truth nominal/cloud tiles emitted as `compact_hazard_alert`.

### Required Metrics & Unit Tests
- Overall Accuracy, **Macro-F1**, Hazard Recall / Precision, **Missed-Hazard Rate**, **False-Alert Rate**.
- **Uniform ECE** (15 bins), **Adaptive ECE** (15 equal-mass bins), **Multi-class Brier Score**, **NLL**.
- **Pareto Sweep** over $\tau \in [0, 1]$: Downlink Saved (%) at missed-hazard operating points (e.g., `≤ 1%`, `≤ 2%`, `≤ 5%` missed hazard), plus **Paired Bootstrap 95% CIs** ($B = 1000$, fixed seed).
- **Logit Parity** (for later gates against adapted `BF16` reference): shift-invariant centered max abs error, logit RMSE, mean & p99 $D_{\text{KL}}$, argmax flip rate.
- CPU unit tests (`tests/test_eval_metrics.py`, `tests/test_platform_guard.py`) verifying analytical ECE/Brier/NLL, Pareto monotonicity (higher $\tau$ → monotonically non-increasing Missed-Hazard Rate and non-increasing Downlink Saved), and platform flag guards (`jetson_edge_verified` rejected off ARM64; `rtx3090_server` rejected on non-3090 GPUs).

---

## 4. Part C — Unadapted & Non-VLM Baselines (`artifacts/s0/`)

1. Run the **unadapted `BF16` VLM** on `cal_fit` and `val_eval` (`rtx3090_server`), saving raw option logits locally under `build/s0/` (SHA-256 recorded in artifact JSON) and committing full metrics + Rule-1 timing (`≥ 20` warmup, `≥ 200` timed, synchronized) to `artifacts/s0/unadapted_bf16_eval.json`.
2. Train the **non-VLM baseline** strictly on `train_adapt`, save its `cal_fit` and `val_eval` logits, and commit metrics + timing to `artifacts/s0/non_vlm_baseline_eval.json`.
3. Write a concise `artifacts/s0/README.md` summarizing the dataset, baseline gap, and exact reproduction commands.

---

## 5. Exit Criteria (Gate S0)

- [x] `docs/adr/0001-modality-dataset-and-model-pin.md` and `benchmarks/PROVENANCE.md` committed.
- [x] Frozen 3-split lockfile committed; `tests/test_split_integrity.py`, `tests/test_eval_metrics.py`, `tests/test_platform_guard.py` pass.
- [x] Unadapted `BF16` VLM baseline and lightweight non-VLM baseline evaluated on `val_eval` and committed in `artifacts/s0/` with full provenance (`rtx3090_server`).
- [x] `uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest` passes cleanly.
- [x] Any Colab spend logged and `≤ 15 CCU` (`Active assignments: 0`).

---

## Decision log

- 2026-12-01 decision: Created Gate `S0` specification enforcing geographic/scene-grouped three-split isolation (`train_adapt`/`cal_fit`/`val_eval`), honest non-VLM baseline comparison, and pre-registered downlink byte accounting while leaving exact dataset and VLM backbone pinning to Gate `S0` reconnaissance (`ADR-0001`).
- 2026-12-01 finding: Sen1Floods11 was rejected as primary dataset: its own STAC catalog declares `"license": "proprietary"` for the hand-labelled source and label collections and the GitHub repository has no licence file, so the permissive licence cannot be verified from the canonical source. (brief: stop on unverified licences)
- 2026-12-01 decision: Primary dataset candidate is MMFlood (Zenodo record 6534637, v1.0.0, CC-BY-4.0, single `mmflood.zip`, md5 `2817eb94107f1c96ef68d843010bdf97`): Sentinel-1 IW GRD VV/VH plus Copernicus EMS flood masks for 95 events in 42 countries, which allows country-grouped splits. (licence stated on the record; scripted anonymous download; genuine SAR signal)
- 2026-12-01 decision: Only the MMFlood `s1_raw` (Copernicus Sentinel data) and `mask` (Copernicus EMS) layers are used. The `hydro` layer (OpenStreetMap, ODbL) and `DEM` layer are not read, so no label or input depends on share-alike data. Consequence: there is no permanent-water ground truth, and the triage taxonomy is built from the EMS flood fraction only. (licence policy allows CC-BY / Copernicus open data, not ODbL)
- 2026-12-01 finding: every entry of `mmflood.zip` is Deflate64 (zip method 9), which Python `zipfile` and libarchive cannot decode; the builder extracts with Info-ZIP `unzip` (Deflate64 build), restricted to `activations.json`, `mmflood/*/s1_raw/*.tif` and `mmflood/*/mask/*.tif` (hydro/DEM never extracted, checked after extraction).
- 2026-12-01 deviation: the first build grouped by the raw `country` field, which left "Belgium" in `cal_fit` and "Belgium, Netherlands" in `train_adapt` (likewise Finland / "Finland, Sweden"). Fixed before any model output was read: groups are now connected components of countries that co-occur in one event (`country_groups`), and `test_no_country_in_two_splits` enforces it. Frozen result: `train_adapt` 7,524 tiles / 28 groups, `cal_fit` 994 / 4, `val_eval` 1,494 (672 hazard) / 4 groups, 11 events. (geography-disjointness was the contract; the field format broke it)
- 2026-12-01 finding: `val_eval` holds only 4 country groups and 11 events, so tile-level bootstrap CIs understate uncertainty; S0 scoring also reports event-level (cluster) bootstrap CIs. `cal_fit` has only 9 `major_flood` tiles, so S3 must use global (not per-class) calibration parameters.
- 2026-12-01 finding: LoRA smoke on the RTX 3090 (rank 8, batch 1, BF16, decoder linears): base train/serve logit max-abs 0.038, adapter-vs-merged 0.063, merged served-vs-HF 0.014, no argmax flips; peak 19.6 GiB. Local S1 training is feasible without Colab.
- 2026-12-01 decision: full snapshot verification skips the `prepared/` entries of `SHA256SUMS` (torch-inductor caches for basal's compiled mode, absent from the local snapshot and never read by the eager BF16 path); every other listed file, including `model.safetensors`, is hashed before a scored run. (same rule as the sibling project's verified run)
- 2026-12-01 finding: S0 complete on `rtx3090_server`. `val_eval`: zero-shot VLM Macro-F1 0.297 / hazard recall 0.058 / ECE 0.234 vs. ResNet-18 0.511 / 0.564 / 0.123 and spectral rule 0.473 / 0.540 / 0.047 (event-cluster CIs in `artifacts/s0/`). Colab spend 0 CCU, `Active assignments: 0` (balance 200.00). cal_fit-chosen tau missed its cap on val_eval for VLM@2% (2.4%) and spectral@1% (1.2%), reported as measured.
- 2026-12-02 decision (owner): `eo-triage-v1` stays frozen as is, including the narrow `val_eval` (4 groups, 11 events); every later gate reports event-cluster bootstrap CIs next to tile-level ones. The downloaded `mmflood.zip` was deleted to free disk; `build_dataset.py` re-downloads and MD5-checks it on a rebuild. (test results were already seen, so a re-drawn test split would not be blind)
