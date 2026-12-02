# Gate S2 evidence — quantization across two GPU architectures and GPU tile preparation

Generated JSON, never hand-edited. Model: the S1 merged snapshot (`eo-s1-lora-f1`). Same benchmark,
lockfile, prompt, preprocessing, byte model and evaluator (`eo_triage.eval.scoring`) as S0 and S1.
Recipes and decisions: [ADR-0003](../../docs/adr/0003-quantization-and-prep.md); full log:
[`docs/specs/s2-quantization.md`](../../docs/specs/s2-quantization.md). Colab: 4.86 CCU (cap 30),
VM stopped, `Active assignments: 0`.

| File | Content |
| --- | --- |
| `w4a16_calibration.json`, `w4a16_build.json` | `cal_fit` 256 / 738 calibration/check split (no `val_eval`), GPTQ W4A16 build record |
| `*_check.json`, `l4/*_check.json` | pre-`val_eval` checks on the 738 `cal_fit` check tiles, with fixed limits |
| `*_timing.json`, `l4/*_timing.json` | Rule-1 timing (20 warm-up + 200 timed, batch 1, cache-cold distinct tiles), peak memory |
| `l4/merged_rebuild.json` | merged model rebuilt on the VM from the public base + S1 adapter: 9 / 9 files identical to the local snapshot |
| `*_eval.json` | every row scored on `cal_fit` + `val_eval` (`adapted_bf16_eval.json` is the S1 row, re-scored identically) |
| `comparison.json` | paired bootstrap deltas on `val_eval` against the S1 eager row, tile-level and event-cluster |
| `tile_prep_profile*.json` | tile-prep share of end-to-end time (eager 7.6%, vLLM W4A16 15.0%) |
| `tile_prep_kernel.json`, `tile_prep_kernel_nsys.json`, `tile_prep_dram.json` | Triton kernel parity on every `cal_fit` + `val_eval` tile, Rule-1 timing, Nsight Systems and Nsight Compute DRAM traffic |

## `val_eval` results (1,494 tiles; read once per row)

| Row | Platform | Macro-F1 | Hazard recall | ECE (uniform) | Brier | NLL | Flips vs. S1 eager |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 eager BF16 (reference) | `rtx3090_server` | 0.671 | 0.839 | 0.037 | 0.357 | 0.595 | — |
| vLLM BF16 | `rtx3090_server` | 0.673 | 0.830 | 0.036 | 0.355 | 0.594 | 1.0% |
| vLLM GPTQ W4A16 | `rtx3090_server` | 0.673 | 0.826 | 0.032 | 0.354 | 0.592 | 1.6% |
| vLLM W4A16 + GPU tile prep | `rtx3090_server` | 0.673 | 0.826 | 0.032 | 0.354 | 0.592 | 1.6% (0 vs. W4A16) |
| Eager BF16 | `colab_l4_sm89` | 0.672 | 0.841 | 0.034 | 0.356 | 0.595 | 0.3% |
| vLLM BF16 | `colab_l4_sm89` | 0.673 | 0.835 | 0.033 | 0.355 | 0.595 | 0.9% |
| vLLM FP8 (native) | `colab_l4_sm89` | 0.674 | 0.833 | 0.030 | 0.353 | 0.591 | 2.7% |

Paired hazard-recall deltas against S1 eager (event-cluster 95% CI): vLLM BF16 −0.9 pp [−2.0, −0.3]
and W4A16 −1.3 pp [−2.5, −0.5] exclude zero; L4 rows include zero. No Macro-F1 or ECE delta excludes
zero. FP8 against L4 vLLM BF16: 2.5% flips, mean KL 3.6e-3; W4A16 against vLLM BF16: 1.0%, 9.4e-4.
vLLM on the L4 is not deterministic across processes (identical inputs: up to 1 / 738 flips in
BF16, 7 / 738 in FP8; exactly zero on the RTX 3090), so L4 drift figures include that noise.

Downlink at the 5% missed-hazard cap (τ from `cal_fit`): every row saves 27.0–28.0% with
2.4–2.8% missed; the 1% cap is missed by every row (1.19%), as in S1. Calibration is Gate S3.

## Timing (Rule 1, batch 1)

| Row | Platform | p50 / p95 / p99 ms | tiles/s | Peak GiB |
| --- | --- | --- | --- | --- |
| S1 eager BF16 | `rtx3090_server` | 196.2 / 199.9 / 203.0 | 5.08 | 15.5 |
| vLLM BF16 | `rtx3090_server` | 112.0 / 115.9 / 117.9 | 8.82 | 18.05* |
| vLLM W4A16 | `rtx3090_server` | 106.9 / 111.1 / 113.1 | 9.30 | 12.69* |
| vLLM W4A16 + GPU tile prep | `rtx3090_server` | **92.6** / 94.3 / 96.8 | **10.71** | 12.69* |
| Eager BF16 | `colab_l4_sm89` | 418.5 / 425.0 / 427.7 | 2.39 | 15.5 |
| vLLM BF16 | `colab_l4_sm89` | 166.7 / 172.0 / 174.7 | 5.92 | 18.03* |
| vLLM FP8 | `colab_l4_sm89` | 173.3 / 179.9 / 182.3 | 5.68 | 13.95* |
| vLLM BF16 + GPU tile prep | `colab_l4_sm89` | 140.8 / 143.4 / 144.0 | 7.10 | 18.03* |
| vLLM FP8 + GPU tile prep | `colab_l4_sm89` | 147.5 / 151.7 / 160.4 | 6.67 | 13.95* |

\* vLLM peaks include the 2 GiB KV pool. The fused L4 rows have checks and timing only (no
`val_eval` logits); their model input is the RTX 3090-verified bit-identical one.

## Tile preparation (RTX 3090)

Composite: 0 mismatching pixels of 163 M; `pixel_values` bitwise equal (BF16 and fp32) on every
`cal_fit` and `val_eval` tile. Per tile, 19.3 ms (CPU reference) → 0.85 ms (GPU, resident) /
1.11 ms (host output); DRAM traffic 76.8 MB in 47 kernels (unfused PyTorch) → 2.2 MB in 3 kernels.

## Reproduce

Commands: `CLAUDE.md` → "Commands (Gate S2)"; L4 rows: `benchmarks/colab/s2_l4_vm.sh` on the VM.
Scoring: `uv run python benchmarks/scripts/score_s2.py`.
