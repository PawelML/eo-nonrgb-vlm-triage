# Repository instructions — eo-nonrgb-vlm-triage

## Source of truth

- Read [`docs/roadmap.md`](docs/roadmap.md) and [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) before planning or implementing work.
- First gate specification: [`docs/specs/s0-dataset-and-baseline.md`](docs/specs/s0-dataset-and-baseline.md).
- Create or update a focused specification in `docs/specs/` before implementing a non-trivial gate or subsystem.
- Record architecture-changing decisions (primary non-RGB modality & dataset pin, model backbone pin, adaptation recipe, quantization recipe, edge runtime, calibration/escalation policy) in `docs/adr/`.
- Append every non-trivial decision, deviation, silicon finding, or open question to the `## Decision log` section of the active spec or `docs/IMPLEMENTATION_PLAN.md` when it happens:
  `- YYYY-MM-DD decision|deviation|finding|question: … (why)`
- Never silently weaken accepted gates, metrics, splits, or thresholds. If hardware or empirical evidence disproves a premise, report it honestly as `missed` or log a formal ADR before pivoting.

## Self-contained public repository rules

- This repository is standalone and intended to be public. Never copy, quote, or reference private HQ workspace files, commercial plans, employment details, or NDA-protected data.
- Keep all code self-contained under `src/`: the repository must install, test and run from a fresh clone, so never import from a sibling checkout at runtime (no path dependencies, no `sys.path` tricks).
- **Reuse from `basal-omni-inference-opt` is allowed (owner decision, 2026-12-01).** Code from that repository (same author, Apache-2.0) may be copied deliberately into `src/` with a header naming the source file and commit. Its verified `basal-omni-1.0-mini` checkpoint snapshot may be used through a `--model` path after checking the pinned `SHA256SUMS`. The upstream `basal` engine is a normal pinned dependency. Do not copy code from the other sibling repositories (`drawing-extraction-vlm`, `edge-3d-vlm-perception`, `delta-robot`) without a new owner decision.

## Specification-driven workflow & agent autonomy

This plan is deliberately written as a **high-leverage engineering brief with clear invariants**, not a rigid line-by-line script, so a strong autonomous agent (e.g., Claude Opus 5.5 or GPT 6.2 Sol) can adapt architecture and recipes to what real data and silicon reveal.

**The agent may decide and adapt autonomously:**
- Internal package layout, CLI design, helper scripts, and test organization under `src/`, `benchmarks/`, `profiling/`, `tests/`.
- **Primary non-RGB modality and public dataset pin (Gate `S0`, recorded in ADR-0001):** choosing between permissive public **Thermal IR / SWIR wildfire + cloud triage** (e.g., Sen2Fire / Landsat thermal-SWIR / CloudSEN12) and **Sentinel-1 SAR** (e.g., Sen1Floods11 / OpenSARShip / BigEarthNet-S1) after verifying clean scripted downloadability, permissive licence, and genuine non-RGB signal.
- **Primary VLM / typed-decision backbone pin (Gate `S0`, recorded in ADR-0001):** evaluating `basal-omni-mini` (Gemma 4 E4B single-pass typed-decision) as primary candidate, or pivoting to a compact open Apache-2.0 VLM (e.g., Qwen2.5-VL / Qwen3-VL 3B–4B with single-pass logit extraction) if LoRA merging or Jetson export hits a documented blocker — plus choosing the fair non-VLM sanity baseline (spectral rule or lightweight CNN/ViT trained on `train_adapt`).
- **Non-RGB preprocessing & band-mapping strategy:** physical scaling (e.g., log-dB SAR scaling, brightness-temperature / SWIR false-color composites, percentile/fixed radiometric clipping) and whether to implement a fused OpenAI Triton tile-prep kernel in Gate `S2` based on profiling evidence.
- **Adaptation (`S1`), quantization (`S2`), and calibration (`S3`) recipes:** LoRA rank/target modules, `FP8` backend on Colab L4 (`vLLM` / `llm-compressor` / `torchao`), `W4A16` recipe on RTX 3090, and post-hoc calibration/escalation methods (temperature scaling, affine scaling, split-conformal / selective-risk thresholds fitted strictly on `cal_fit`).
- **Jetson edge runtime selection (Gate `S4`, recorded in ADR-0004):** choosing `TensorRT-Edge-LLM`, `TensorRT` + `llama.cpp` ARM64 CUDA, or `vLLM` ARM64 based on actual JetPack 6.2 / TRT 10.3 compatibility and memory footprint on the physical 16 GB Orin NX.

**Hard invariants the agent must NEVER violate:**
1. **Strict three-split isolation (`train_adapt` / `cal_fit` / `val_eval`).** Zero sample, tile, scene, or geographic-region overlap across splits, enforced by automated unit test and SHA-256 lockfile.
   - `train_adapt`: LoRA/QLoRA weights and non-VLM baseline training ONLY.
   - `cal_fit`: quantization activation calibration, temperature/affine scaling, and downlink-escalation threshold fitting ONLY.
   - `val_eval`: strictly read-only final test set. **Never tune hyperparameters, prompts, recipes, or thresholds on `val_eval`.**
2. **Honest baselines required.** Every adapted or quantized VLM result must sit beside (a) the unmodified `BF16` zero-shot baseline and (b) a lightweight non-VLM baseline trained on the exact same `train_adapt` split.
3. **No silent threshold relaxation.** If a target (downlink reduction, missed-hazard cap, ECE recovery, memory footprint, or soak stability) misses, report it honestly as `missed` with full evidence and root cause.
4. **Cloud GPU (Google Colab) guardrails:**
   - Invoke via `colab --auth=adc` (use `--config /tmp/<job>.json` if running parallel jobs).
   - Check balance with `colab --auth=adc usage` before any `A100` run or job expected to exceed 10 CCUs.
   - Prefer `colab --auth=adc run` (auto-teardown). Every `colab new` MUST have a matching `colab stop` and verified `Active assignments: 0` before ending a turn/phase.
   - Respect the per-gate CCU caps in `docs/IMPLEMENTATION_PLAN.md`; **stop and ask the owner** before exceeding a gate cap or spending >120 CCUs cumulative.
5. **No unverified system changes & no `MAXN_SUPER` on Jetson.** Never run `sudo`, modify drivers/kernel params, or change Jetson `nvpmodel` power modes without explicit owner approval. Never run `MAXN_SUPER` (id 0).
6. **No fake platform flags.** Never emit `"platform": "jetson_edge_verified"` off physical ARM64 Jetson silicon, and never emit `"platform": "rtx3090_server"` from a cloud Colab VM.

## Hard measurement rules

1. **Synchronized GPU timing (Rule 1).** Every latency/throughput benchmark runs ≥ 20 warmup iterations and ≥ 200 timed iterations with `torch.cuda.Event(enable_timing=True)` or explicit `torch.cuda.synchronize()` at boundaries, reporting **`p50`, `p95`, `p99` ms** and **tiles/s**. Unsynchronized wall-clock GPU timing is invalid.
2. **Numerical & logit parity (Rule 2).** Every custom preprocessing kernel, quantized model, or compiled edge engine must have a parity check against the reference `BF16` path (reporting max abs error, logit RMSE, KL divergence, and argmax flip rate on `val_eval`).
3. **Calibration & triage completeness (Rule 3).** Any adapted, quantized, or edge result without full `val_eval` measurements of **Macro-F1, Hazard Recall / Missed-Hazard Rate, False Alarm Rate, Uniform & Adaptive ECE, Brier, NLL, and Downlink Compression vs. Missed-Hazard Pareto points** has status `unverified` and cannot pass a gate.
4. **Hardware truth (Rule 4).**
   - Colab A100 runs record `"platform": "colab_a100_sm80"`; Colab L4 runs record `"platform": "colab_l4_sm89"` (with live GPU model, driver, CUDA, and PyTorch versions).
   - Local workstation RTX 3090 (Ampere SM 8.6, no native FP8) records `"platform": "rtx3090_server"`.
   - Physical Jetson Orin NX 16 GB (ARM64 SM 8.7, JetPack 6.2 / L4T 36.4.3, CUDA 12.6, TensorRT 10.3) records `"platform": "jetson_edge_verified"` along with exact `nvpmodel` power mode and cooling/pacing conditions.
5. **Like-for-like comparisons (Rule 5).** Compare models, precisions, and platforms on the exact same frozen `val_eval` split, radiometric preprocessing contract, taxonomy, and downlink byte-accounting formula.
6. **Artifact provenance (Rule 6).** Generated JSON files under `artifacts/` are evidence, not hand-edited summaries. Every artifact records: `git_commit`, `platform`, GPU/SoC model, driver/CUDA/PyTorch/runtime versions, exact checkpoint + HF revision SHA, dataset lockfile SHA, power mode (edge), and reproduction command.

## Data and licences

- Repository licence: Apache-2.0.
- **Permissive open civilian data and weights only** (Apache-2.0, MIT, BSD, CC-BY, CC0, Copernicus/Sentinel open licence, NASA/USGS public domain). Zero ITAR/export-controlled, commercial, or restrictive non-commercial datasets. Verify and record exact licences in `benchmarks/PROVENANCE.md` before download.
- Raw tiles/rasters stay out of git (`benchmarks/data/` is git-ignored); commit deterministic download/prep scripts and SHA-256 split lockfiles in `benchmarks/frozen/`.

## Quality gates

Workstation development uses Python 3.12 with `uv` (`uv.lock` committed). Code executed directly on the physical Jetson must remain compatible with **Python 3.10** (JetPack 6.2 system Python). Ephemeral Colab scripts run under Colab's live Python/PyTorch stack (currently Python 3.13 / CUDA 13.0) and must log their live runtime versions.

Before marking any code slice complete, run from repository root (the `server` and `plots`
extras provide torch and matplotlib, which mypy and part of the CPU test suite need; a bare
`uv sync` is not enough):

```bash
uv sync --extra server --extra plots
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

Mark hardware-dependent tests with `@pytest.mark.gpu` (local RTX 3090), `@pytest.mark.colab` (cloud Colab VM), and `@pytest.mark.jetson` (physical Orin NX) so CPU-only tests (split integrity, calibration math, downlink Pareto accounting, platform guards) always run fast anywhere.
