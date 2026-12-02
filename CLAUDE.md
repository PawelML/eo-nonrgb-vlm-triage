# CLAUDE.md

This file provides guidance to coding agents working in this repository.

@AGENTS.md

`AGENTS.md` (imported above) is authoritative: hard invariants (three-split isolation, Colab CCU guardrails, platform provenance, honest baselines), measurement rules, licence policy, and the decision-log format.

## Start here

1. Read `docs/roadmap.md` and `docs/IMPLEMENTATION_PLAN.md` for the overall hypotheses, gate structure (`S0`–`S5`), CCU budget, and design space.
2. Read `docs/specs/s0-dataset-and-baseline.md` before starting Gate `S0`.

## Environment

- The venv lives on the data disk: `.venv` -> `/data/eo-nonrgb-vlm-triage/venv`. Data, tiles, logits and
  checkpoints live under `/data/eo-nonrgb-vlm-triage/` (never in git); export
  `HF_HOME=/data/eo-nonrgb-vlm-triage/hf-cache` for any Hugging Face access.
- Extras: `data` (rasterio, dataset build), `server` (basal engine, torch, peft; RTX 3090 runs).
- The model snapshot is passed with `--model` and verified against its pinned `SHA256SUMS`.

## Commands (Gate S0)

```bash
# quality gates (CPU only; needs the server and plots extras for torch and matplotlib)
uv sync --extra server --extra plots
uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest
# frozen benchmark: download (MD5-checked), extract s1_raw + mask only, tile, split, lock
uv run --extra data python benchmarks/scripts/build_dataset.py --root /data/eo-nonrgb-vlm-triage/datasets/mmflood
# non-VLM baselines (ResNet-18 + spectral logistic), train_adapt only
uv run --extra server python benchmarks/scripts/train_baselines.py --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1
# unadapted BF16 VLM logits on cal_fit + val_eval, with Rule-1 timing
uv run --extra server python benchmarks/scripts/run_vlm_zero_shot.py --model <snapshot> --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1
# metrics, downlink curves and bootstrap CIs -> artifacts/s0/
uv run python benchmarks/scripts/score_s0.py
# S1 feasibility: image-aware LoRA train + merge parity on train_adapt
uv run --extra server python benchmarks/scripts/lora_feasibility.py --model <snapshot> --root /data/eo-nonrgb-vlm-triage/datasets/mmflood/eo-triage-v1
```

## Commands (Gate S1)

```bash
# LoRA training on train_adapt (fit part), checkpoints selected on the internal holdout
uv run --extra server python benchmarks/scripts/train_lora.py --model <snapshot> --root <root>/eo-triage-v1 --run-name f1 --scope decoder --class-weights inv_sqrt --lr 1e-4 --steps 600
# fp32 merge, basal snapshot export, parity -> artifacts/s1/merge_parity.json
uv run --extra server python benchmarks/scripts/merge_lora.py --model <snapshot> --root <root>/eo-triage-v1 --run-dir /data/eo-nonrgb-vlm-triage/build/s1/runs/f1 --out /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1
# adapted row logits (cal_fit + val_eval, once) and Rule-1 timing, then scoring -> artifacts/s1/
uv run --extra server python benchmarks/scripts/run_vlm_zero_shot.py --model /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1 --root <root>/eo-triage-v1 --adapted-from artifacts/s1/merge_parity.json --out-dir /data/eo-nonrgb-vlm-triage/build/s1/vlm
uv run python benchmarks/scripts/score_s1.py
```

## Commands (Gate S2)

```bash
# separate environments on /data: venv-quant (llm-compressor 0.15.0), venv-vllm (vLLM 0.31.0)
Q=/data/eo-nonrgb-vlm-triage/venv-quant/bin/python; V=/data/eo-nonrgb-vlm-triage/venv-vllm/bin/python
# GPTQ W4A16: cal_fit 256/738 split and calibration inputs (main env), then the build
uv run --extra server python benchmarks/scripts/build_w4a16_calibration.py --model /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1 --root <root>/eo-triage-v1
$Q benchmarks/scripts/build_w4a16.py --model /data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1 --calibration /data/eo-nonrgb-vlm-triage/build/s2/w4a16_calibration_inputs.pt --output /data/eo-nonrgb-vlm-triage/models/eo-s2-w4a16-gptq
# vLLM rows: check (738 cal_fit check tiles) -> logits (cal_fit + val_eval once) -> Rule-1 timing
$V benchmarks/scripts/run_vllm.py --row vllm_w4a16 --checkpoint /data/eo-nonrgb-vlm-triage/models/eo-s2-w4a16-gptq --provenance artifacts/s2/w4a16_build.json --root <root>/eo-triage-v1 --check --reference /data/eo-nonrgb-vlm-triage/build/s2/vllm_bf16/check_logits.npz
#   then the same with --logits, then --time; add --prep fused for the GPU tile-prep kernels
# tile-prep profile, kernel parity/timing, Nsight summary
uv run --extra server python profiling/profile_tile_prep.py --model <snapshot> --root <root>/eo-triage-v1
uv run --extra server python profiling/prep_kernel.py --model <snapshot> --root <root>/eo-triage-v1
# Colab L4 rows: benchmarks/colab/s2_l4_vm.sh on the VM; outputs under /data/eo-nonrgb-vlm-triage/build/s2/l4
# scoring of every S2 row that exists -> artifacts/s2/
uv run python benchmarks/scripts/score_s2.py
```

## Commands (Gate S5)

```bash
# master table, provenance and figures from committed JSON evidence (CPU only)
uv run --extra plots python benchmarks/scripts/build_summary.py
# quality gates
.venv/bin/ruff format --check . && .venv/bin/ruff check . && .venv/bin/mypy && .venv/bin/pytest
```

## Modules

- `eo_triage.data`: taxonomy and labelling rule, grouped split assignment and leakage checks, SAR dB scaling and false-colour PNG.
- `eo_triage.eval`: the shared evaluator (`scoring`), classification and calibration metrics, downlink byte model and Pareto sweep, bootstrap CIs, logit parity.
- `eo_triage.prep`: Gate S2 GPU tile preparation: Triton SAR composite kernel, bit-exact Gemma 4 image-prep kernels (copied from the sibling), and the swap into the engines (`fused`).
- `eo_triage.quant`: `cal_fit` calibration split and the GPTQ W4A16 recipe.
- `eo_triage.vlm`: basal engine runner (single-pass option-logit readout), the frozen prompt, and LoRA training / fp32 merge / snapshot export (`lora`).
- `eo_triage.baseline`: ResNet-18 and spectral logistic baselines.
- `eo_triage.platform`, `eo_triage.provenance`: platform-flag guards and artifact provenance.
