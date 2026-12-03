# eo-nonrgb-vlm-triage

Calibrated non-RGB Earth-Observation sensor triage and simulated on-board LEO downlink compression across cloud GPUs (Google Colab **A100** / **L4 native FP8**), workstation Ampere (**RTX 3090**), and physical embedded ARM64 (**NVIDIA Jetson Orin NX 16 GB**).

**Status:** Gate `S0` complete (frozen Sentinel-1 flood benchmark, honest baselines: [`artifacts/s0/`](artifacts/s0/README.md)). Gate `S1` complete (LoRA-adapted BF16 model, `val_eval` Macro-F1 0.671 vs. 0.297 unadapted and 0.511 ResNet-18: [`artifacts/s1/`](artifacts/s1/README.md), recipe [ADR-0002](docs/adr/0002-nonrgb-adaptation-recipe.md)). Gate `S2` complete (GPTQ W4A16 on the RTX 3090 and native FP8 on a Colab L4 keep Macro-F1 at 0.67; W4A16 with a Triton GPU tile-prep kernel runs at 92.6 ms per tile vs. 196 ms: [`artifacts/s2/`](artifacts/s2/README.md), [ADR-0003](docs/adr/0003-quantization-and-prep.md)). Gate `S3` complete (thresholds fitted on `cal_fit` hold every missed-flood cap on `val_eval`; at a 5% cap the W4A16 model saves 23.4% of downlink under the single-threshold policy and 55.0% with an alert threshold at a 10% false-alarm cap, so the 60% target is missed: [`artifacts/s3/`](artifacts/s3/README.md), [ADR-0005](docs/adr/0005-calibration-and-escalation.md)). Gate `S4` complete (the W4A16 model on the physical Jetson Orin NX 16 GB at 40W keeps `val_eval` Macro-F1 0.671 and the 5% missed-flood cap, at 525 ms and 15.5 J per tile and 11.2 GB; the 30-minute paced soak missed its memory-growth, over-current and clock thresholds: [`artifacts/s4/`](artifacts/s4/README.md), [ADR-0004](docs/adr/0004-jetson-edge-runtime.md)). Gate `S5` complete (one script-generated comparison of every row across the four platforms, with a source for every number: [`artifacts/summary/report.md`](artifacts/summary/report.md); fresh-clone reproductions bit-exact on the RTX 3090 and the Jetson, 1 of 100 answers different on a Colab A100: [`artifacts/s5/`](artifacts/s5/)). Evidence records the commit IDs from before the author e-mail was rewritten for publication; [`docs/provenance/`](docs/provenance/README.md) maps them to the current IDs.

See [`docs/roadmap.md`](docs/roadmap.md) for gates and acceptance criteria, [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) for the high-level execution plan and agent design space, and [`docs/specs/s0-dataset-and-baseline.md`](docs/specs/s0-dataset-and-baseline.md) for the Gate `S0` contract.

## Motivation

Two practical engineering bottlenecks intersect in modern Earth Observation (EO) and industrial non-RGB inspection:

1. **The non-RGB domain gap:** Standard Vision-Language Models (and single-pass typed-decision models like `basal-omni-mini`) are pretrained overwhelmingly on natural RGB imagery. On raw **Thermal IR / SWIR** or **Synthetic Aperture Radar (SAR)** tiles, out-of-the-box models exhibit high false-alarm rates, missed anomalies, and poorly calibrated confidence scores.
2. **The LEO on-board downlink bottleneck:** Earth-observation satellites capture far more data than narrow S/X-band downlinks can transmit, and 40–70% of optical/IR acquisitions are cloud-occluded or nominal background. Autoregressive VLMs that emit free-form JSON waste energy and risk malformed output; a **single-pass calibrated triage model** over a closed action taxonomy (`discard_nominal_or_cloud`, `compact_hazard_alert`, `uncertain_downlink_raw`) enables a controllable Pareto tradeoff between **downlink volume saved** and **missed-hazard rate**.
3. **Cross-architecture precision & physical edge truth:** Adapting weights on cloud HBM GPUs (**Colab A100**), quantizing to **native FP8 (Colab L4 SM 8.9)** vs **W4A16 (RTX 3090 SM 8.6)**, and deploying **INT4** onto physical flight-class edge silicon (**Jetson Orin NX 16 GB**) exposes how quantization shifts calibration (`ECE`) and the downlink Pareto frontier — and measures real **Joules/tile**, unified RAM footprint, and sustained thermal behavior that cloud GPUs cannot simulate.

## Target Hardware

| Platform Flag | Device | Architecture & Memory | Primary Role in This Project |
| :--- | :--- | :--- | :--- |
| `colab_a100_sm80` | Google Colab NVIDIA A100 | x86_64, Ampere SM 8.0, 40/80 GB HBM2e | `QLoRA` / `LoRA` domain adaptation (`train_adapt`), heavy ablations |
| `colab_l4_sm89` | Google Colab NVIDIA L4 | x86_64, Ada SM 8.9, 22–24 GB GDDR6 | **Native FP8** quantization, serving, and calibration/Pareto comparison |
| `rtx3090_server` | Local NVIDIA GeForce RTX 3090 | x86_64, Ampere SM 8.6, 24 GB GDDR6X | Zero-cost local debugging, `BF16`/`W4A16` baselines, `nsys`/`ncu` profiling, optional Triton prep kernel (no native FP8) |
| `jetson_edge_verified` | Physical Jetson Orin NX 16 GB | ARM64, SM 8.7, 16 GB Unified RAM, JetPack 6.2 (CUDA 12.6, TRT 10.3) | Physical edge deployment: `INT4` latency, **Joules/tile**, Unified RAM, 30-min duty-cycled orbital soak, on-device Pareto/ECE (`40W` default; optional owner-approved `15W`/`25W`; never `MAXN_SUPER`) |

## Layout

| Path | Purpose |
| :--- | :--- |
| `AGENTS.md` | Authoritative engineering rules, hard invariants, autonomy scope, and measurement standards |
| `CLAUDE.md` | Thin agent entrypoint pointing to `AGENTS.md` |
| `docs/roadmap.md` | Problem statement, target hardware, and Gates `S0`–`S5` |
| `docs/IMPLEMENTATION_PLAN.md` | Flexible execution plan, hypotheses, CCU budget, agent design space, and decision log |
| `docs/specs/` | Focused per-gate contracts (starting with `s0-dataset-and-baseline.md`) |
| `docs/adr/` | Architecture Decision Records (modality/dataset/model pin, adaptation recipe, quantization, edge runtime) |
| `benchmarks/` | Deterministic dataset builders, `PROVENANCE.md`, and frozen SHA-256 split lockfiles (`train_adapt` / `cal_fit` / `val_eval`) |
| `src/` | Triage runner interface, non-RGB tile preprocessing, calibration & downlink Pareto evaluator, quantization & edge harnesses |
| `profiling/` | `nsys`/`ncu` (RTX 3090) and `tegrastats`/INA3221 power-soak (Jetson) scripts and parsers |
| `tests/` | Split-leakage checks, Pareto/calibration math tests, platform guards, numerical parity tests |
| `artifacts/` | Generated, versioned JSON evidence, Pareto curves, reliability diagrams, and cross-platform summary |

## Licence

Apache License 2.0. All third-party datasets, checkpoints, and tools must carry permissive open licences (verified and logged in `benchmarks/PROVENANCE.md` and `docs/adr/0001-modality-dataset-and-model-pin.md`).
