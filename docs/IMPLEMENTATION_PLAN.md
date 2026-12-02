# Implementation Plan: Non-RGB Sensor VLM Adaptation, Calibration & On-Board LEO Downlink Triage

> **Status:** Planned (Drafted 2026-12-01; awaiting Gate `S0` Plan Brief approval)  
> **Target Implementer:** Strong autonomous engineering agent (e.g., Claude Opus 5.5 or GPT 6.2 Sol) working under [`AGENTS.md`](../AGENTS.md)  
> **Hardware Envelope:** Google Colab (`A100` + `L4` native FP8, total budget ≤ 110 CCU inside 200 CCU/mo tier) + local RTX 3090 (SM 8.6, 24 GB) + physical Jetson Orin NX 16 GB (`jetson_edge_verified`).  
> **Design Philosophy:** Specify clear falsifiable hypotheses, hard invariants, exit criteria, and CCU caps — while leaving dataset pinning, model/runtime selection, code layout, and optimization recipes open to silicon-driven engineering judgment.

---

## 0. Executive Summary & Core Hypotheses

### 0.1 Problem Framing
Earth-Observation (EO) satellites and industrial non-RGB inspection platforms share two compounding problems:
1. **Non-RGB distribution shift:** Open VLMs (and single-pass typed-decision models like `basal-omni-mini`) are trained on 8-bit sRGB photographs, whereas real orbital and industrial payloads output **12–16 bit Thermal IR / SWIR** or **Synthetic Aperture Radar (SAR)** backscatter. Zero-shot RGB models hallucinate hazards, trigger high false-alarm rates, and output overconfident probabilities.
2. **Downlink & edge energy constraints:** On-board LEO links are narrow and intermittent, and 40–70% of frames are clouds or nominal background. Rather than generating fragile 80-token JSON descriptions on every tile, an on-board **single-pass calibrated triage model** maps each tile to calibrated probabilities over a closed action set:
   - `discard_nominal_or_cloud` → drop tile on board (~0 bytes downlinked, telemetry counter only),
   - `compact_hazard_alert` → downlink compact structured alert packet + small metadata/crop (~100×–1000× smaller than raw multi-band tile),
   - `uncertain_downlink_raw` → safety fallback triggered whenever calibrated confidence falls below a threshold $\tau$ fitted on `cal_fit` (downlinks the full raw tile so rare or ambiguous hazards are never silently dropped).

### 0.2 Four Falsifiable Engineering Hypotheses

| ID | Hypothesis | How We Test It |
| :--- | :--- | :--- |
| **H1 (Non-RGB Failure)** | Out-of-the-box RGB-pretrained VLM / `basal-omni-mini` exhibits poor recall/F1 or miscalibrated confidence (`ECE`) on raw non-RGB EO tiles, producing an unacceptable missed-hazard vs. downlink-savings tradeoff. | Gate `S0`: unmodified `BF16` baseline vs. lightweight non-VLM baseline on frozen `val_eval`. |
| **H2 (Adaptation + Calibration Gain)** | `LoRA`/`QLoRA` adaptation on `colab_a100_sm80` (`train_adapt` only) + post-hoc calibration & selective escalation fitted strictly on `cal_fit` sharply improves Macro-F1 and shifts the **Downlink Savings vs. Missed-Hazard Rate** Pareto frontier well ahead of the unadapted VLM (and clarifies honestly where it beats or trails a lightweight CNN/spectral baseline). | Gates `S1` & `S3`: paired bootstrap 95% CIs on frozen `val_eval`. |
| **H3 (Cross-Architecture Precision Drift)** | Comparing **Colab L4 native `FP8` (SM 8.9)**, **RTX 3090 `W4A16` (SM 8.6)**, and **Jetson `INT4` (SM 8.7)** quantifies real latency/memory gains and measures whether quantization silently perturbs triage calibration (`ECE`) or breaks the missed-hazard guarantee — and whether `cal_fit` recalibration restores it. | Gates `S2`, `S3`, `S4`: logit parity (`KL`, RMSE, flip rate) + before/after recalibration Pareto curves. |
| **H4 (Physical Edge Feasibility)** | Deploying the adapted quantized model onto physical Jetson Orin NX 16 GB (`jetson_edge_verified`) yields real **Joules/tile**, Unified RAM footprint, and 30-min orbital-pass duty-cycled thermal/over-current measurements — exposing hardware constraints invisible in cloud benchmarks. | Gate `S4`: `tegrastats` / INA3221 power-rail telemetry + Rule-1 timing + physical Jetson `val_eval` logits. |

---

## 1. Colab CCU & Compute Budget (Hard Guardrails)

Local RTX 3090 (`0 CCU`) handles all development, dry runs, unit tests, `W4A16`, and `nsys`/`ncu` profiling. Google Colab is used strictly for clean, reproducible runs that need `A100` (40/80 GB HBM) or `L4` (native SM 8.9 FP8).

| Gate | Cloud GPU Usage | Soft Target | Hard Cap (Stop & Ask) |
| :--- | :--- | ---: | ---: |
| `S0` | Optional quick `L4` smoke check (primary baselines run locally on RTX 3090) | 0–5 CCU | **15 CCU** |
| `S1` | `colab_a100_sm80`: radiometric ablation + `LoRA`/`QLoRA` adaptation (`train_adapt`) | 20–35 CCU | **50 CCU** |
| `S2` | `colab_l4_sm89`: native `FP8` quantization, Rule-1 timing, `cal_fit`/`val_eval` logit dump | 10–20 CCU | **30 CCU** |
| `S3` | CPU / local RTX 3090 calibration & Pareto analysis | 0 CCU | **5 CCU** |
| `S4` | Physical Jetson Orin NX + local RTX 3090 export (0 Colab needed) | 0 CCU | **5 CCU** |
| `S5` | CPU / local report aggregation & spot verification | 0 CCU | **5 CCU** |
| **Total** | Fits comfortably inside one 200 CCU/mo Google AI Pro cycle | **~30–60 CCU** | **110 CCU** |

**Operational rules:** Always invoke `colab --auth=adc`. Check `colab --auth=adc usage` before any `A100` run. Prefer `colab --auth=adc run` (auto-teardown). Every `colab new` must end with `colab stop` and verified `Active assignments: 0`.

---

## 2. Gate-by-Gate Plan (With Explicit Agent Design Space)

### Gate S0 — Modality/Dataset Freeze, Model Pin & Unadapted Baselines

**Objective:** Lock a clean, permissive, real-world non-RGB EO benchmark with zero geographic leakage, pin the model architecture in `ADR-0001`, implement the evaluation library, and record honest unadapted and non-VLM baselines before any training.

**Agent Design Space (decide & justify in `docs/adr/0001-modality-dataset-and-model-pin.md`):**
1. **Primary non-RGB modality & dataset (pick ONE primary dataset to keep scope sharp):**
   - *Option A — Thermal IR / SWIR Wildfire + Cloud Triage:* e.g., **Sen2Fire** (Sentinel-2 SWIR/multispectral + Sentinel-5P aerosol/wildfire) or **Landsat-8/9 Thermal/SWIR wildfire + cloud** or **CloudSEN12** augmented with open thermal/SWIR fire tiles. Naturally models the exact LEO cloud-discard + fire-alert downlink story.
   - *Option B — Sentinel-1 SAR Hazard Triage:* e.g., **Sen1Floods11** (flood/water vs nominal + hand-labeled split) or **OpenSARShip** / **BigEarthNet-S1** (maritime/hazard vs ocean clutter). Clean 2-channel (`VV`, `VH`) radar data with real speckle noise where RGB VLMs struggle strongly.
   - *Selection criteria:* Permissive open civilian licence, reliable scripted download (no manual web clicks or CAPTCHAs), sufficient geographic diversity for region-grouped splitting, and non-trivial difficulty (unadapted baseline neither 99% saturated nor pure random noise).
2. **Primary VLM / typed-decision backbone:**
   - *Primary candidate:* **`basal-omni-mini` (Gemma 4 E4B)** single-pass typed-decision model — directly leverages single-pass calibrated option logits without JSON parsing. *Practical foresight:* Gemma 4 E4B carries ~5.6 GB of 16-bit Per-Layer Embeddings (observed ~11.1 GB footprint on 16 GB Jetson Orin NX in `TensorRT-Edge-LLM`). Verify early in `S0` whether LoRA fine-tuning + lossless merge back to `BF16` + downstream `L4 FP8` and Jetson `INT4` export is clean.
   - *Permitted alternative:* If Gemma 4 E4B LoRA-merge or `L4 FP8` / Jetson export hits a clean technical blocker, the agent may pin a compact Apache-2.0 VLM (e.g., **Qwen2.5-VL-3B** or **Qwen3-VL-4B**) operated in **single-pass closed-option logit mode** (exact same zero-decode triage contract!) and still optionally score `basal-omni-mini` zero-shot as a comparison row. Document the trade-off in `ADR-0001`.
3. **Lightweight non-VLM sanity baseline:**
   - Pick a fast, honest domain baseline trained only on `train_adapt` (e.g., compact `ResNet-18` / `ConvNeXt-Tiny` / `DINOv2` linear probe or physics spectral-index threshold classifier on raw non-RGB bands). This prevents "AI slop" claims by showing whether a 3B–4B VLM actually earns its compute (for example via richer multi-class context, natural-language task conditioning, or better out-of-distribution uncertainty calibration).

**Non-Negotiable Invariants:**
- **Three strictly disjoint splits** grouped by geographic scene/tile/event ID (zero spatial overlap!):
  - `train_adapt` (for LoRA/QLoRA and non-VLM training),
  - `cal_fit` (≥ 400 tiles, for quantization calibration + temperature/conformal threshold fitting),
  - `val_eval` (≥ 600 tiles, strictly held out).
- Lock all splits and file hashes in `benchmarks/frozen/<dataset>.lock.json` and enforce zero overlap by automated test.
- Implement and unit-test the **Downlink Triage & Calibration Evaluator**:
  - Macro-F1, Per-Class Recall, **Missed-Hazard Rate (FNR on hazard classes)**, **False Alarm Rate (FPR)**,
  - Uniform & Adaptive **ECE** (15 bins), **Brier**, **NLL**,
  - **Simulated Downlink Accounting** (explicit byte model fixed in `S0` spec: raw multi-band tile bytes vs. compact alert packet bytes vs. discard telemetry bytes) → **Downlink Volume Saved (%)** across confidence escalation thresholds $\tau$, producing the full **Downlink Savings vs. Missed-Hazard Rate Pareto curve** and **Area Under Risk-Downlink Curve**, plus 1,000-resample paired bootstrap 95% CIs.
- Record unadapted `BF16` VLM baseline (`val_eval` + `cal_fit` logits) and non-VLM baseline (`rtx3090_server`).

**Exit Criteria (`S0`):**
- [ ] `docs/adr/0001-modality-dataset-and-model-pin.md` and `benchmarks/PROVENANCE.md` committed with verified permissive licences.
- [ ] Frozen 3-split lockfile passes zero-leakage unit tests; evaluator math tests pass.
- [ ] Unadapted `BF16` baseline and non-VLM baseline committed in `artifacts/s0/` with full provenance and Rule-1 timing.

---

### Gate S1 — Non-RGB Domain Adaptation on Colab A100 (`train_adapt` only)

**Objective:** Close the non-RGB domain gap without leaking `cal_fit` or `val_eval`, and quantify how much gain comes from **radiometric band representation** vs. **weight adaptation (`LoRA`/`QLoRA`)**.

**Agent Design Space:**
- Run a small, principled ablation on `train_adapt` (with internal validation carve-out strictly inside `train_adapt` — never touching `cal_fit` or `val_eval`!):
  1. **Radiometric preprocessing / false-color mapping** (e.g., naive linear stretch vs. physics-aware log-dB SAR / SWIR-TIR false-color composite + fixed physical dynamic range so calibration stays stable across orbits).
  2. **Adaptation recipe on `colab_a100_sm80`:** `LoRA` / `QLoRA` targeting vision projector + LLM attention/MLP (and optionally vision encoder adapters if the non-RGB gap is primarily low-level spatial/spectral), using a single-pass classification/logit cross-entropy objective matching inference!
- Merge LoRA weights losslessly back to a standalone `BF16` checkpoint (verify merged vs adapter-attached logit parity) so downstream `FP8`, `W4A16`, and Jetson `INT4` quantizers consume a standard model cleanly.
- Record the exact recipe, training curve, CCU spent, and `train_adapt`-only hygiene proof in `docs/adr/0002-nonrgb-adaptation-recipe.md`.

**Exit Criteria (`S1`):**
- [x] Adapted merged `BF16` model evaluated on `val_eval` (`artifacts/s1/`) alongside unadapted `BF16` and non-VLM baseline with paired bootstrap 95% CIs.
- [x] Clear, statistically significant improvement over unadapted `BF16` on Hazard Recall / Macro-F1 (or honest root-cause analysis if adaptation underperforms the non-VLM baseline).
- [x] Colab A100 spend logged and within the `S1` CCU cap; `Active assignments: 0` verified.

---

### Gate S2 — Cross-Architecture Quantization (`L4` Native FP8 + `RTX 3090` W4A16) & Tile-Prep Profile

**Objective:** Benchmark the adapted model across two distinct server GPU architectures — **Ada SM 8.9 native FP8 (`colab_l4_sm89`)** and **Ampere SM 8.6 `W4A16` (`rtx3090_server`)** — and profile whether non-RGB 16-bit tile preparation warrants a fused Triton kernel.

**Agent Design Space:**
- **Colab L4 (`colab_l4_sm89`) — Native FP8:** Quantize the merged adapted model to `FP8` (`W8A8 FP8` dynamic or `cal_fit`-calibrated static scaling via `vLLM` / `llm-compressor` / `torchao`). Measure Rule-1 synchronized latency (`p50`/`p95`/`p99`), tiles/s, peak VRAM, and dump `cal_fit` + `val_eval` raw option logits vs. `L4 BF16`.
- **Local RTX 3090 (`rtx3090_server`) — `W4A16` (no native FP8):** Quantize using `cal_fit` only (AWQ/GPTQ Marlin or best verified recipe) and run Rule-1 timing + `cal_fit`/`val_eval` logit dump vs. `RTX 3090 BF16`.
- **Profiler-Driven Non-RGB Tile Prep (RTX 3090 `nsys`/`ncu`):** Profile 16-bit GeoTIFF/multi-band array → radiometric scale/clip → resize/normalize → tensor cast. If preprocessing is a meaningful fraction of pipeline latency (or as a standalone verified GPU micro-kernel if clean and high-ROI), implement a fused **OpenAI Triton** non-RGB tile-prep kernel verified to `max_abs_error ≤ 1e-3` against the NumPy/PyTorch reference with `ncu` DRAM traffic comparison; otherwise document the profiled breakdown and skip it cleanly in `ADR-0003`.

**Exit Criteria (`S2`):**
- [x] Rule-1 timing, peak VRAM, and full `val_eval` logit parity (`KL`, RMSE, argmax flip rate) recorded for `colab_l4_sm89` (`BF16` + native `FP8`) and `rtx3090_server` (`BF16` + `W4A16`).
- [x] `cal_fit` and `val_eval` logits saved for Gate `S3`; zero `val_eval` leakage during quantization calibration.
- [x] `docs/adr/0003-quantization-and-prep.md` committed; Colab L4 CCU spend within cap and `Active assignments: 0`.

---

### Gate S3 — Calibration (`ECE`) & Downlink Triage Pareto Frontier Study

**Objective:** Turn raw model logits into a **trustworthy on-board downlink policy** and measure how precision (`BF16` vs `L4 FP8` vs `3090 W4A16`) affects safety guarantees.

**Agent Design Space:**
- Strictly on **`cal_fit`**, fit:
  1. Post-hoc probability calibration (scalar temperature scaling; optionally compare affine / vector scaling or Dirichlet calibration if scalar $T$ leaves systematic non-RGB class bias).
  2. Selective escalation thresholds $\tau$ (e.g., Clopper-Pearson upper confidence bound or split-conformal risk control targeting nominal missed-hazard caps such as **≤ 2%** and **≤ 5%**) that route uncertain tiles to `uncertain_downlink_raw`.
- Evaluate on frozen **`val_eval`** (with 1,000-sample paired bootstrap 95% CIs) across ALL models:
  - Unadapted `BF16`, Non-VLM baseline, Adapted `BF16`, Adapted `L4 FP8` (raw + recalibrated), Adapted `3090 W4A16` (raw + recalibrated).
- Generate scripted plots in `artifacts/s3/plots/`:
  - **Downlink Volume Saved (%) vs. Missed-Hazard Rate (%)** Pareto curves (the centerpiece figure of the project!),
  - Reliability diagrams (`ECE` before/after recalibration),
  - Confusion & escalation breakdown (which hard tiles get safely escalated to `uncertain_downlink_raw`).

**Exit Criteria (`S3`):**
- [x] Complete `val_eval` table (Macro-F1, Missed-Hazard Rate, FAR, Uniform/Adaptive ECE, Brier, NLL, Downlink Savings % at operating points) with 95% bootstrap CIs committed in `artifacts/s3/`.
- [x] Recalibrated `L4 FP8` and `3090 W4A16` recover `ECE` within `+0.015` of adapted `BF16` and hold nominal missed-hazard bounds (or any miss is diagnosed and logged in `ADR-0004`). **Met** (0.038 and 0.029 vs. 0.034; every cap held); the record is `ADR-0005` because `ADR-0004` is the S4 runtime.
- [x] Target operating point checked honestly: **≥ 60% simulated downlink volume reduction** at the declared missed-hazard cap (pre-registered in `S0`/`S3` spec before reading `val_eval`). **Missed**: 23.4% under the S0 policy and 55.0% under the owner's two-threshold policy (W4A16, 5% cap); best point 55.3%, no event-level upper bound reaches 60% (`ADR-0005`).

---

### Gate S4 — Physical Edge Deployment, Energy (`J/tile`) & Orbital Soak (`jetson_edge_verified`)

**Objective:** Prove the adapted, quantized triage pipeline on physical flight-class embedded silicon (**NVIDIA Jetson Orin NX 16 GB**), measuring the physical metrics cloud GPUs cannot provide.

**Agent Design Space (`docs/adr/0004-jetson-edge-runtime.md`):**
- Select and build the best verified ARM64 `INT4` runtime on the physical Jetson Orin NX (JetPack 6.2 / L4T 36.4.3 / CUDA 12.6 / TRT 10.3) — e.g., `TensorRT-Edge-LLM` (reusing verified Gemma 4 / VLM lessons where applicable), `TensorRT` + `llama.cpp` CUDA ARM64, or `vLLM` ARM64.
- **Physical Benchmarks (`"platform": "jetson_edge_verified"`):**
  - Default **`40W` mode (`nvpmodel` id 4)** — never `MAXN_SUPER`. *(Optional: if the owner approves switching `nvpmodel` via `sudo`, add **`15W` and `25W`** sweeps to map the full LEO satellite power-budget Pareto curve: `15W` vs `25W` vs `40W` in **Joules/tile** and **tiles/min**!)*
  - **Rule-1 latency & throughput:** `B = 1` (continuous orbital frame stream) and optionally `B = 4`, reporting `p50`/`p95`/`p99` ms and tiles/s.
  - **Energy per tile (`Joules/tile`):** Compute directly from synchronized Jetson power-rail readings (`tegrastats` `VDD_IN` / sysfs INA3221 sensors) integrated over steady-state timed passes.
  - **Unified RAM footprint:** Peak delta & total system RAM from `/proc/meminfo` and `tegrastats`.
  - **30-Minute Orbital-Pass Soak Test:** Note that this physical Jetson board is **fanless**; run a realistic sustained orbital capture duty cycle (e.g., 1 tile/s continuous or orbital burst cadence — pre-declared before running!), logging temperature, GPU clock, hardware over-current counters, memory slope (MB/min), and p99 latency drift.
  - **Close the `val_eval` Calibration & Pareto Loop:** Dump physical Jetson logits on `cal_fit` and `val_eval`, fit `cal_fit` calibration/escalation thresholds, and append the `jetson_edge_verified` row directly into the Gate `S3` Pareto table and plots!

**Exit Criteria (`S4`):**
- [x] All edge evidence carries `"platform": "jetson_edge_verified"` with verified `nvpmodel`, JetPack/CUDA/TRT versions, and git commit. **Met** (`artifacts/s4/`; workstation computations on board scores record `rtx3090_server` with `scores_platform`).
- [x] Rule-1 latency, **Joules/tile**, peak Unified RAM, and 30-min soak analysis committed in `artifacts/s4/`. **Met** (B = 1: 524.6 ms p50, 1.90 tiles/s, 15.5 J/tile; 11.24 GB footprint). The soak itself missed its memory, over-current and clock thresholds (p99 drift met); reported as measured in ADR-0004.
- [x] Physical Jetson `val_eval` Macro-F1, Missed-Hazard Rate, ECE, and Downlink Savings % verified and appended to the cross-platform Pareto table (`< 1.5 pp` F1 drop vs adapted `BF16`, or honest miss analysis). **Met** (0.671 vs 0.671 raw, drop 0.02 pp; missed floods 1.6%; ECE 0.034; saved 24.0% / 54.6%; `artifacts/s4/s4_eval.json`, S5 summary).

---

### Gate S5 — Cross-Platform Summary, Reproducibility & Public Release Audit

**Objective:** Produce one clean, script-generated engineering summary comparing all four hardware tiers (`colab_a100_sm80`, `colab_l4_sm89`, `rtx3090_server`, `jetson_edge_verified`) and verify end-to-end reproducibility.

**Exit Criteria (`S5`):**
- [x] Script-generated `artifacts/summary/summary.json`, `artifacts/summary/report.md`, and master figures comparing: unadapted `BF16`, non-VLM baseline, adapted `BF16`, `L4 FP8`, `3090 W4A16`, and physical Jetson `INT4` (Macro-F1, Missed-Hazard Rate, Downlink Savings %, ECE, Latency, VRAM/RAM, Joules/tile, Colab CCU cost). **Met, except CCU cost**: every other column is filled from committed JSON with a source pointer; Colab spend is recorded in the gates' decision logs, not in JSON, so the appendix gives the reason instead of a number.
- [ ] All CPU quality gates (`ruff`, `mypy`, `pytest`) pass cleanly; zero private/commercial references; all dataset & model licences verified in `benchmarks/PROVENANCE.md`. **Partly met (2026-12-02):** checks pass in a fresh clone (with the `server` and `plots` extras); licences verified at their sources; no commercial or employer reference, but the commit author address, three recorded home paths and the recorded workspace folder name wait for the owner's release decision (`docs/specs/s5-summary.md`).

---

## 3. Key Risks & Practical Stop Rules

| Risk | Likelihood | Concrete Mitigation / Stop Rule |
| :--- | :--- | :--- |
| **Lightweight CNN / spectral rule beats adapted VLM** on narrow single-modality accuracy. | Medium | **Treat as a valuable scientific finding, not a failure to hide!** Report both honestly; analyze where the VLM wins or loses (e.g., multi-class semantic edge cases, uncertainty calibration / escalation quality, or zero-shot transfer to a held-out hazard subtype). |
| **Gemma 4 E4B (`basal-omni-mini`) LoRA merge or 11 GB Jetson footprint** causes friction. | Medium | Audit early in Gate `S0` before spending A100 CCUs. Either proceed with documented trade-offs (11 GB still fits 16 GB Orin NX) or pivot cleanly to a compact Apache-2.0 3B–4B VLM in `ADR-0001`. |
| **Geographic/scene leakage** inflates accuracy on EO tiles. | Medium–High | Group strictly by satellite scene / event / MGRS grid tile before splitting into `train_adapt` / `cal_fit` / `val_eval`; enforce in automated tests. |
| **Colab VM leak burns CCU budget.** | Low–Medium | Default to `colab --auth=adc run` (auto-teardown); run `colab --auth=adc usage` before/after every cloud stage; enforce hard per-gate CCU caps. |
| **Fanless Jetson over-current or thermal throttling** during continuous back-to-back load. | High (known on fanless J4012 at 40W) | Pre-declare a realistic orbital duty cycle (e.g., 1 tile/s) alongside peak throughput, log hardware OC counters honestly, and request owner approval if testing `15W`/`25W` `nvpmodel` modes. |

---

## Decision log

- 2026-12-01 decision: Initialized `eo-nonrgb-vlm-triage` as a standalone public-ready repository combining non-RGB EO sensor adaptation/calibration (Colab A100 + L4 native FP8 + RTX 3090) with calibrated on-board LEO downlink triage deployed to physical Jetson Orin NX 16 GB (`S0`–`S5`, hard Colab budget cap 110 CCU).
- 2026-12-01 decision: Owner approved Plan Brief `eo-s0`; Gate `S0` execution started. (owner approval in session)
- 2026-12-01 decision: Large local files (datasets, Hugging Face cache, Python environment, logits) live under `/data/eo-nonrgb-vlm-triage/` on the workstation; the repository keeps only scripts, lockfiles and JSON evidence. (owner instruction; the root disk is 98% full)
- 2026-12-01 decision: `AGENTS.md` sibling-repository rule changed by owner decision: code from `basal-omni-inference-opt` may be copied deliberately with a source header, and its verified `basal-omni-1.0-mini` snapshot is used via `--model` after the pinned `SHA256SUMS` check; runtime imports from sibling checkouts stay forbidden so a fresh clone still works. (owner instruction; the sibling repository has no remote yet, so a git dependency is impossible)
- 2026-12-01 decision: Gate S0 closed (see `docs/specs/s0-dataset-and-baseline.md` decision log, ADR-0001, `artifacts/s0/`). H1 supported: the unadapted VLM is significantly worse than both non-VLM baselines on Macro-F1, ECE and Brier. LoRA smoke shows S1 can run on the local RTX 3090 (19.8 GiB peak, batch 1); the S1 brief proposes local training with Colab A100 as fallback.
- 2026-12-02 decision (owner): S1 brief `eo-s1` approved: adaptation runs on the local RTX 3090 first, Colab A100 only as fallback (cap 50 CCU).
- 2026-12-02 deviation: S1 trained on the local RTX 3090 (0 CCU) instead of Colab A100; the A100 was not needed (16.1 GiB peak with gradient checkpointing). Platform for all S1 evidence: `rtx3090_server`.
- 2026-12-02 deviation: S1 ran no radiometric / colour-mapping ablation (the fixed dB false-colour composite was kept); the band-representation vs. weight-adaptation split stays open. (budget went to the adaptation axes; see `docs/specs/s1-adaptation.md`)
- 2026-12-02 finding: Gate S1 closed: adapted BF16 `val_eval` Macro-F1 0.671 vs. 0.297 unadapted and 0.511 ResNet-18 (event-cluster CIs exclude zero); evidence `artifacts/s1/`, recipe ADR-0002.
- 2026-12-02 decision (owner): S2 brief `eo-s2` approved: W4A16 on the local RTX 3090, FP8 and BF16 on Colab L4 (cap 30 CCU), tile-prep profile with a data-backed Triton decision.
- 2026-12-02 finding: Gate S2 closed: across vLLM BF16, GPTQ W4A16 (RTX 3090) and native FP8 (Colab L4) `val_eval` Macro-F1 stays 0.671–0.674 and ECE 0.030–0.037; vLLM and W4A16 lose 0.9 / 1.3 pp hazard recall (CIs exclude zero); W4A16 + Triton GPU tile prep is the fastest row (92.6 ms p50, 12.7 GiB). 4.86 CCU. Evidence `artifacts/s2/`, ADR-0003.
- 2026-12-02 decision (owner): S3 brief `eo-s3` approved; secondary two-threshold downlink policy with a 10% false-alarm cap added beside the S0 policy; S4 Jetson candidate is the GPTQ W4A16 model.
- 2026-12-02 finding: S3 `val_eval` pass done (`artifacts/s3/s3_eval.json`): every missed-hazard cap held (Clopper–Pearson rule); ECE recovery met; 60% target missed under both policies (best 55.3%, two thresholds). The pre-registered vector scaling did not transfer (prior shift between `cal_fit` and `val_eval`). Details: `docs/adr/0005-calibration-and-escalation.md`.
- 2026-12-02 decision (owner): S3 60% downlink target accepted as missed; the project proceeds to S4. The edge policy uses the uncorrected option scores (centred, T = 1) with thresholds fitted on `cal_fit` (ADR-0005 §3 recommendation). Brief `eo-s4` approved (Jetson deployment of the GPTQ W4A16 model at 40W; no `sudo`, no power-mode change, no Colab).
- 2026-12-02 finding: Gate S4 closed (see `docs/specs/s4-jetson.md` decision log, ADR-0004, `artifacts/s4/`). The GPTQ W4A16 model on the physical Jetson Orin NX at 40W matches the server (0.70% `cal_fit` flips vs vLLM W4A16) and keeps `val_eval` Macro-F1 (0.671, drop 0.02 pp), the 5% missed-flood cap (1.6%) and ECE (0.034); 524.6 ms and 15.5 J per tile; 11.24 GB. The 30-minute paced soak met p99 drift and missed memory slope/growth, over-current and clock-cap thresholds. 0 CCU.
