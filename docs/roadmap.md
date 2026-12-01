# Roadmap — eo-nonrgb-vlm-triage

## Problem

Build and rigorously benchmark a **calibrated, single-pass non-RGB Earth-Observation (EO) triage pipeline** designed for simulated **on-board LEO downlink compression**, spanning cloud adaptation/FP8 silicon, local workstation Ampere, and physical edge ARM64 hardware:

1. **Non-RGB domain adaptation (`colab_a100_sm80`):** Standard RGB-pretrained VLMs and typed-decision models (`basal-omni-mini` or compact open Apache-2.0 VLMs) suffer false alarms, missed hazards, and poor calibration on raw **Thermal IR / SWIR** or **Synthetic Aperture Radar (SAR)** imagery. Measure the exact unadapted failure mode, adapt cleanly on a frozen `train_adapt` split (`LoRA`/`QLoRA`), and compare honestly against both unadapted `BF16` and a lightweight non-VLM baseline trained on the same split.
2. **Cross-architecture quantization & calibration (`colab_l4_sm89` + `rtx3090_server`):** Quantize the adapted triage model to **native FP8 on Google Colab L4 (Ada SM 8.9)** and **W4A16 on local RTX 3090 (Ampere SM 8.6)**, measure whether quantization distorts probability calibration (`ECE`, Brier, NLL) or shifts the **downlink savings vs. missed-hazard rate Pareto frontier**, and test post-hoc recalibration + selective escalation (`uncertain_downlink_raw`) fitted strictly on `cal_fit`.
3. **Physical orbital-class edge verification (`jetson_edge_verified`):** Deploy the adapted, quantized triage model onto the physical **NVIDIA Jetson Orin NX 16 GB** (JetPack 6.2, CUDA 12.6, TensorRT 10.3). Measure real **Joules/tile**, tiles/s, peak Unified RAM, a 30-minute orbital-pass duty-cycled thermal/memory soak, and verify the full `val_eval` calibration and downlink Pareto curve directly from physical Jetson logits.

## Target Hardware

- **Cloud Adaptation (`colab_a100_sm80`):** Google Colab NVIDIA A100 (SM 8.0, 40/80 GB HBM2e) via `colab --auth=adc` — `QLoRA`/`LoRA` adaptation and ablations.
- **Cloud Native FP8 (`colab_l4_sm89`):** Google Colab NVIDIA L4 (SM 8.9, 22–24 GB) via `colab --auth=adc` — native FP8 quantization, throughput, and calibration comparison.
- **Workstation (`rtx3090_server`):** NVIDIA GeForce RTX 3090 (SM 8.6, 24 GB GDDR6X, no native FP8) — zero-cost local development, `BF16`/`W4A16` baselines, `nsys`/`ncu` profiling, optional fused Triton non-RGB tile-prep kernel.
- **Physical Edge (`jetson_edge_verified`):** NVIDIA Jetson Orin NX 16 GB (ARM64 SM 8.7, 16 GB Unified RAM, fanless industrial enclosure, JetPack 6.2 / L4T 36.4.3, CUDA 12.6, TensorRT 10.3; default `40W` mode id 4; optional owner-approved `15W`/`25W` sweep; never `MAXN_SUPER`).

## Gates

### S0 — Modality/Dataset Freeze, Model Pin, and Unadapted Baselines
Select and freeze one primary permissive civilian non-RGB EO modality (Thermal IR/SWIR wildfire + cloud triage OR Sentinel-1 SAR hazard triage) into three strictly disjoint geographic/scene-grouped splits (`train_adapt` / `cal_fit` / `val_eval`) with SHA-256 lockfiles and zero leakage. Pin the primary VLM / typed-decision backbone in `ADR-0001`, implement the calibration & downlink-Pareto evaluator (unit-tested), and record both the unadapted `BF16` VLM baseline and a lightweight non-VLM baseline on `val_eval`.

### S1 — Non-RGB Domain Adaptation on Colab A100 (`train_adapt` only)
Run radiometric/band-mapping ablations and `LoRA`/`QLoRA` adaptation on `colab_a100_sm80` strictly using `train_adapt`, keeping total Colab spend within the gate CCU cap. Merge and verify the adapted `BF16` model on `val_eval` against both the unadapted `BF16` baseline and the non-VLM baseline (Macro-F1, Missed-Hazard Rate, False Alarm Rate, ECE, and Downlink Pareto frontier).

### S2 — Cross-Architecture Quantization (`L4` Native FP8 vs `RTX 3090` W4A16) & Preprocessing Profile
Quantize the adapted model using `cal_fit` only: **native FP8 on `colab_l4_sm89`** and **`W4A16` on `rtx3090_server`**. Run Rule-1 synchronized latency/throughput/VRAM benchmarks and logit-parity checks against adapted `BF16`. Profile end-to-end non-RGB tile preparation (`nsys`/`ncu` on RTX 3090) and implement a fused OpenAI Triton 16-bit multi-band tile-prep kernel if profiling shows a meaningful bottleneck (or log a data-backed decision to skip it).

### S3 — Calibration (`ECE`) & On-Board Downlink Triage Pareto Study
Fit post-hoc probability calibration (temperature / affine scaling) and selective-escalation thresholds (`discard_nominal_or_cloud` vs `compact_hazard_alert` vs `uncertain_downlink_raw`) strictly on `cal_fit`. Evaluate the complete **Downlink Volume Saved vs. Missed-Hazard Rate** Pareto frontier (with 95% paired bootstrap CIs) on `val_eval` across unadapted `BF16`, non-VLM baseline, adapted `BF16`, `L4 FP8`, and `3090 W4A16`. Target: substantial downlink reduction (≥ 60% simulated byte reduction) at a strict missed-hazard operating point (≤ 2% or ≤ 5% missed hazards, depending on dataset prevalence — fixed before seeing `val_eval`) and recalibrated ECE within `+0.015` of adapted `BF16`.

### S4 — Physical Edge Deployment, Energy (`J/tile`) & Thermal Soak (`jetson_edge_verified`)
Deploy the adapted, quantized `INT4` triage model onto the physical Jetson Orin NX 16 GB (`40W` default; optional owner-approved `15W`/`25W` orbital power-budget sweep). Record Rule-1 `p50`/`p95`/`p99` latency, tiles/s, **Joules/tile** (from hardware power rails / `tegrastats`), peak Unified RAM, a 30-minute orbital-pass duty-cycled soak test (logging temperature, clocks, over-current counters, memory slope, and tail latency drift), and close the `val_eval` Pareto + calibration loop directly on physical Jetson logits.

### S5 — Reproducible Cross-Platform Report & Public Release Audit
Generate the scripted master comparison table and figures (`artifacts/summary/`) across `colab_a100_sm80`, `colab_l4_sm89`, `rtx3090_server`, and `jetson_edge_verified` (accuracy/F1, missed-hazard rate, downlink savings %, ECE, latency, VRAM/RAM, J/tile, and Colab CCU cost). Verify CPU + spot hardware reproducibility, licence provenance, and privacy hygiene.
