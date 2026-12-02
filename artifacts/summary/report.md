# Gate S5 cross-platform summary

Evidence revision `8c8e762cbab7a73214f2f72fb3b17550021a7edd`. Regenerate with `uv run --extra plots python benchmarks/scripts/build_summary.py`.

Classification and policy results use the frozen `val_eval` split. The downlink columns use operating points fitted on `cal_fit` at the 5% missed-flood cap. S0–S2 use the empirical point. Both S3 triage rows use recalibrated scores. The S4 adapted BF16, vLLM W4A16 and Jetson W4A16 triage rows all use raw scores with thresholds from the S4 fit. Both gates use Clopper–Pearson for the single-threshold policy.

The S3 and S4 server triage evaluations scored saved logits. Jetson request timings start with decoded images. GPU memory is peak VRAM. Jetson peak board RAM is the batch-1 peak reported by tegrastats. A100 timing and memory come from the `cal_fit` spot check.

| Row | Gate | Platform | Scores platform | Macro-F1 | Macro-F1 95% CI | Hazard recall | Uniform ECE | S0 saved | S0 missed floods | Two-threshold saved | Two-threshold missed floods | B1 p50 (ms) | B1 p95 (ms) | B1 tiles/s | Peak memory | B1 J/tile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spectral logistic | S0 | rtx3090_server |  | 0.473 | [0.372, 0.517] | 54.02% | 0.047 | 22.07% | 4.46% |  |  |  |  |  |  |  |
| ResNet-18 | S0 | rtx3090_server |  | 0.511 | [0.372, 0.566] | 56.40% | 0.123 | 23.82% | 4.61% |  |  | 2.61 | 2.64 | 383.15 |  |  |
| Unadapted BF16 (zero-shot) | S0 | rtx3090_server |  | 0.297 | [0.222, 0.324] | 5.80% | 0.234 | 10.24% | 3.27% |  |  | 195.40 | 199.03 | 5.10 | 15.53 GiB VRAM |  |
| Adapted BF16, eager | S1 | rtx3090_server |  | 0.671 | [0.514, 0.712] | 83.93% | 0.037 | 27.37% | 2.38% |  |  | 196.17 | 199.94 | 5.08 | 15.53 GiB VRAM |  |
| vLLM BF16 | S2 | rtx3090_server |  | 0.673 | [0.512, 0.716] | 83.04% | 0.036 | 27.24% | 2.83% |  |  | 112.03 | 115.88 | 8.82 | 18.05 GiB VRAM |  |
| vLLM W4A16 | S2 | rtx3090_server |  | 0.673 | [0.510, 0.714] | 82.59% | 0.032 | 27.84% | 2.53% |  |  | 106.93 | 111.10 | 9.30 | 12.69 GiB VRAM |  |
| W4A16 + Triton tile prep | S2 | rtx3090_server |  | 0.673 | [0.510, 0.714] | 82.59% | 0.032 | 27.84% | 2.53% |  |  | 92.59 | 94.33 | 10.71 | 12.69 GiB VRAM |  |
| Eager BF16 | S2 | colab_l4_sm89 |  | 0.672 | [0.516, 0.715] | 84.08% | 0.034 | 28.04% | 2.53% |  |  | 418.46 | 425.00 | 2.39 | 15.53 GiB VRAM |  |
| vLLM BF16 | S2 | colab_l4_sm89 |  | 0.673 | [0.517, 0.716] | 83.48% | 0.033 | 26.97% | 2.53% |  |  | 166.66 | 171.96 | 5.92 | 18.03 GiB VRAM |  |
| vLLM FP8 | S2 | colab_l4_sm89 |  | 0.674 | [0.515, 0.715] | 83.33% | 0.030 | 27.57% | 2.38% |  |  | 173.33 | 179.85 | 5.68 | 13.95 GiB VRAM |  |
| Triage, adapted BF16 (S3, recalibrated) | S3 | rtx3090_server |  | 0.645 | [0.463, 0.692] | 78.27% | 0.034 | 23.35% | 1.79% | 55.05% | 1.79% |  |  |  |  |  |
| Triage, vLLM W4A16 (S3, recalibrated) | S3 | rtx3090_server |  | 0.639 | [0.459, 0.682] | 76.79% | 0.029 | 23.35% | 1.64% | 55.05% | 1.64% |  |  |  |  |  |
| Raw-score triage, adapted BF16 (S4 fit) | S4 | rtx3090_server |  | 0.671 | [0.514, 0.712] | 83.93% | 0.037 | 23.35% | 1.79% | 54.52% | 1.79% |  |  |  |  |  |
| Raw-score triage, vLLM W4A16 (S4 fit) | S4 | rtx3090_server |  | 0.673 | [0.510, 0.714] | 82.59% | 0.032 | 23.35% | 1.64% | 53.47% | 1.64% |  |  |  |  |  |
| Jetson W4A16 (TensorRT-Edge-LLM) | S4 | jetson_edge_verified | jetson_edge_verified | 0.671 | [0.510, 0.714] | 83.33% | 0.034 | 23.96% | 1.64% | 54.59% | 1.64% | 524.64 | 525.42 | 1.90 | 12533.00 MiB board RAM | 15.50 |
| Adapted BF16, eager (A100 spot check) | S5 | colab_a100_sm80 |  |  |  |  |  |  |  |  |  | 223.55 | 225.85 | 4.47 | 15.53 GiB VRAM |  |

Cell pointers and SHA-256 digests are in [summary.json](summary.json). Evidence files are [`artifacts/s0/non_vlm_baseline_eval.json`](../../artifacts/s0/non_vlm_baseline_eval.json), [`artifacts/s0/unadapted_bf16_eval.json`](../../artifacts/s0/unadapted_bf16_eval.json), [`artifacts/s1/adapted_bf16_eval.json`](../../artifacts/s1/adapted_bf16_eval.json), [`artifacts/s2/l4_eager_bf16_eval.json`](../../artifacts/s2/l4_eager_bf16_eval.json), [`artifacts/s2/l4_vllm_bf16_eval.json`](../../artifacts/s2/l4_vllm_bf16_eval.json), [`artifacts/s2/l4_vllm_fp8_eval.json`](../../artifacts/s2/l4_vllm_fp8_eval.json), [`artifacts/s2/vllm_bf16_eval.json`](../../artifacts/s2/vllm_bf16_eval.json), [`artifacts/s2/vllm_w4a16_eval.json`](../../artifacts/s2/vllm_w4a16_eval.json), [`artifacts/s2/vllm_w4a16_fused_eval.json`](../../artifacts/s2/vllm_w4a16_fused_eval.json), [`artifacts/s3/s3_eval.json`](../../artifacts/s3/s3_eval.json), [`artifacts/s4/jetson_bench_b1.json`](../../artifacts/s4/jetson_bench_b1.json), [`artifacts/s4/jetson_memory.json`](../../artifacts/s4/jetson_memory.json), [`artifacts/s4/parity_cal_fit.json`](../../artifacts/s4/parity_cal_fit.json), [`artifacts/s4/s4_eval.json`](../../artifacts/s4/s4_eval.json), [`artifacts/s5/a100_spot.json`](../../artifacts/s5/a100_spot.json).

The Jetson `cal_fit` parity analysis ran on `rtx3090_server`. The scores came from `jetson_edge_verified`.

## Reproducibility spot checks

The spot records compare adapted BF16 eager logits on the first 100 `cal_fit` tiles with the S1 RTX 3090 reference. The recorded parity check uses a 2% top-1 flip limit.

| Platform | p50 (ms) | p95 (ms) | Tiles/s | Peak VRAM (GiB) | Top-1 flip rate | Largest centred difference | Parity check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rtx3090_server | 195.55 | 197.36 | 5.11 | 15.53 | 0.00% | 0 | Pass |
| colab_a100_sm80 | 223.55 | 225.85 | 4.47 | 15.53 | 1.00% | 0.062465 | Pass |

Cell pointers and SHA-256 digests are in [summary.json](summary.json). Evidence files are [`artifacts/s5/a100_spot.json`](../../artifacts/s5/a100_spot.json), [`artifacts/s5/rtx3090_spot.json`](../../artifacts/s5/rtx3090_spot.json).

Board fresh-clone check (jetson_edge_verified): a fresh clone at `39f356a` reran the first 20 `cal_fit` tiles with the S4 engines. Its option log-probability archive is byte-identical to the S4 smoke archive (SHA-256 `dff4e7a2e5cf…` vs `dff4e7a2e5cf…`). Evidence files are [`artifacts/s5/jetson_fresh_smoke20_cal_fit.json`](../../artifacts/s5/jetson_fresh_smoke20_cal_fit.json) and [`artifacts/s4/jetson_smoke20_cal_fit.json`](../../artifacts/s4/jetson_smoke20_cal_fit.json).

## Appendix

The 95% confidence intervals resample complete flood events. Classifier metrics are shown as fractions except hazard recall. Policy metrics are percentages.

| Row | Gate | Macro-F1 | Hazard recall | Uniform ECE | S0 saved | S0 missed floods | Two-threshold saved | Two-threshold missed floods |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spectral logistic | S0 | [0.372, 0.517] | [32.19%, 63.85%] | [0.032, 0.194] | [15.28%, 32.15%] | [0.50%, 9.60%] |  |  |
| ResNet-18 | S0 | [0.372, 0.566] | [30.64%, 68.45%] | [0.071, 0.261] | [15.16%, 35.72%] | [1.36%, 14.88%] |  |  |
| Unadapted BF16 (zero-shot) | S0 | [0.222, 0.324] | [0.76%, 8.14%] | [0.171, 0.332] | [8.10%, 13.17%] | [1.63%, 7.50%] |  |  |
| Adapted BF16, eager | S1 | [0.514, 0.712] | [63.16%, 91.25%] | [0.029, 0.115] | [23.64%, 35.26%] | [0.97%, 6.50%] |  |  |
| vLLM BF16 | S2 | [0.512, 0.716] | [62.29%, 90.69%] | [0.032, 0.113] | [23.46%, 35.81%] | [1.22%, 7.49%] |  |  |
| vLLM W4A16 | S2 | [0.510, 0.714] | [61.47%, 90.28%] | [0.027, 0.111] | [24.22%, 35.49%] | [1.15%, 6.64%] |  |  |
| W4A16 + Triton tile prep | S2 | [0.510, 0.714] | [61.47%, 90.28%] | [0.027, 0.111] | [24.22%, 35.49%] | [1.15%, 6.64%] |  |  |
| Eager BF16 | S2 | [0.516, 0.715] | [63.70%, 91.28%] | [0.029, 0.122] | [24.52%, 35.92%] | [1.15%, 6.64%] |  |  |
| vLLM BF16 | S2 | [0.517, 0.716] | [63.55%, 90.96%] | [0.030, 0.108] | [23.07%, 35.50%] | [1.04%, 6.88%] |  |  |
| vLLM FP8 | S2 | [0.515, 0.715] | [62.46%, 90.80%] | [0.025, 0.104] | [23.39%, 36.26%] | [0.81%, 6.84%] |  |  |
| Triage, adapted BF16 (S3, recalibrated) | S3 | [0.463, 0.692] | [57.81%, 86.22%] | [0.033, 0.129] | [19.26%, 31.56%] | [0.44%, 5.37%] | [50.86%, 59.31%] | [0.44%, 5.37%] |
| Triage, vLLM W4A16 (S3, recalibrated) | S3 | [0.459, 0.682] | [56.25%, 84.52%] | [0.027, 0.121] | [19.26%, 31.42%] | [0.30%, 5.16%] | [50.79%, 59.92%] | [0.30%, 5.16%] |
| Raw-score triage, adapted BF16 (S4 fit) | S4 | [0.514, 0.712] | [63.16%, 91.25%] | [0.029, 0.115] | [19.26%, 31.56%] | [0.44%, 5.37%] | [50.66%, 59.21%] | [0.44%, 5.37%] |
| Raw-score triage, vLLM W4A16 (S4 fit) | S4 | [0.510, 0.714] | [61.47%, 90.28%] | [0.027, 0.111] | [19.26%, 31.42%] | [0.30%, 5.16%] | [49.55%, 58.70%] | [0.30%, 5.16%] |
| Jetson W4A16 (TensorRT-Edge-LLM) | S4 | [0.510, 0.714] | [62.46%, 90.72%] | [0.031, 0.118] | [19.90%, 32.27%] | [0.30%, 5.16%] | [50.72%, 59.78%] | [0.30%, 5.16%] |
| Adapted BF16, eager (A100 spot check) | S5 |  |  |  |  |  |  |  |

Cell pointers and SHA-256 digests are in [summary.json](summary.json). Evidence files are [`artifacts/s0/non_vlm_baseline_eval.json`](../../artifacts/s0/non_vlm_baseline_eval.json), [`artifacts/s0/unadapted_bf16_eval.json`](../../artifacts/s0/unadapted_bf16_eval.json), [`artifacts/s1/adapted_bf16_eval.json`](../../artifacts/s1/adapted_bf16_eval.json), [`artifacts/s2/l4_eager_bf16_eval.json`](../../artifacts/s2/l4_eager_bf16_eval.json), [`artifacts/s2/l4_vllm_bf16_eval.json`](../../artifacts/s2/l4_vllm_bf16_eval.json), [`artifacts/s2/l4_vllm_fp8_eval.json`](../../artifacts/s2/l4_vllm_fp8_eval.json), [`artifacts/s2/vllm_bf16_eval.json`](../../artifacts/s2/vllm_bf16_eval.json), [`artifacts/s2/vllm_w4a16_eval.json`](../../artifacts/s2/vllm_w4a16_eval.json), [`artifacts/s2/vllm_w4a16_fused_eval.json`](../../artifacts/s2/vllm_w4a16_fused_eval.json), [`artifacts/s3/s3_eval.json`](../../artifacts/s3/s3_eval.json), [`artifacts/s4/s4_eval.json`](../../artifacts/s4/s4_eval.json).

### Jetson batch-4 and soak evidence

| Jetson run | p50 (ms/request) | p95 (ms/request) | Tiles/s | J/tile |
| --- | --- | --- | --- | --- |
| Batch 4 | 2344.44 | 2349.88 | 1.70 | 18.31 |
| Paced soak | 549.64 | 566.52 | 1.00 | 18.21 |

Cell pointers and SHA-256 digests are in [summary.json](summary.json). Evidence files are [`artifacts/s4/jetson_bench_b4.json`](../../artifacts/s4/jetson_bench_b4.json), [`artifacts/s4/jetson_soak.json`](../../artifacts/s4/jetson_soak.json).

| Soak threshold group (pre-declared in the S4 spec) | Verdict |
| --- | --- |
| p99 drift, last vs first 300 s | met |
| memory slope and growth | missed |
| over-current events and clock cap | missed |

Cell pointers and SHA-256 digests are in [summary.json](summary.json). Evidence files are [`artifacts/s4/jetson_soak_analysis.json`](../../artifacts/s4/jetson_soak_analysis.json).

| Jetson model footprint (GB) | Maximum tegrastats RAM rise (GB) |
| --- | --- |
| 11.24 | 10.18 |

Cell pointers and SHA-256 digests are in [summary.json](summary.json). Evidence files are [`artifacts/s4/jetson_memory.json`](../../artifacts/s4/jetson_memory.json).

### Colab compute units by gate

| Gate | Colab compute units | Reason when blank |
| --- | --- | --- |
| S0 |  | spend recorded in docs/specs/s0-dataset-and-baseline.md decision log only |
| S1 |  | spend recorded in docs/specs/s1-adaptation.md decision log only |
| S2 |  | spend recorded in docs/specs/s2-quantization.md decision log only |
| S3 |  | spend recorded in artifacts/s3/README.md only |
| S4 |  | Colab spend not recorded in JSON |
| S5 |  | Colab spend not recorded in JSON |

Cell pointers and SHA-256 digests are in [summary.json](summary.json). The requested evidence is pending.

## Missing

- **Spectral logistic (S0, rtx3090_server)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). B1 p50 (ms) (not recorded at artifacts/s0/non_vlm_baseline_eval.json#/train_log/spectral_timing/end_to_end/p50_ms). B1 p95 (ms) (not recorded at artifacts/s0/non_vlm_baseline_eval.json#/train_log/spectral_timing/end_to_end/p95_ms). B1 tiles/s (not recorded at artifacts/s0/non_vlm_baseline_eval.json#/train_log/spectral_timing/end_to_end/tiles_per_s). Peak memory (not recorded at artifacts/s0/non_vlm_baseline_eval.json#/peak_vram_gib). Scores platform (no separate platform recorded).
- **ResNet-18 (S0, rtx3090_server)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). Peak memory (not recorded at artifacts/s0/non_vlm_baseline_eval.json#/peak_vram_gib). Scores platform (no separate platform recorded).
- **Unadapted BF16 (zero-shot) (S0, rtx3090_server)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). Scores platform (no separate platform recorded).
- **Adapted BF16, eager (S1, rtx3090_server)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). Scores platform (no separate platform recorded).
- **vLLM BF16 (S2, rtx3090_server)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). Scores platform (no separate platform recorded).
- **vLLM W4A16 (S2, rtx3090_server)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). Scores platform (no separate platform recorded).
- **W4A16 + Triton tile prep (S2, rtx3090_server)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). Scores platform (no separate platform recorded).
- **Eager BF16 (S2, colab_l4_sm89)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). Scores platform (no separate platform recorded).
- **vLLM BF16 (S2, colab_l4_sm89)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). Scores platform (no separate platform recorded).
- **vLLM FP8 (S2, colab_l4_sm89)**. B1 J/tile (Jetson-only measurement). Two-threshold saved, Two-threshold missed floods, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (two-threshold policy not evaluated in this gate). Scores platform (no separate platform recorded).
- **Triage, adapted BF16 (S3, recalibrated) (S3, rtx3090_server)**. B1 J/tile (Jetson-only measurement). B1 p50 (ms), B1 p95 (ms), B1 tiles/s, Peak memory (server triage runtime not benchmarked in S3). Scores platform (no separate platform recorded).
- **Triage, vLLM W4A16 (S3, recalibrated) (S3, rtx3090_server)**. B1 J/tile (Jetson-only measurement). B1 p50 (ms), B1 p95 (ms), B1 tiles/s, Peak memory (server triage runtime not benchmarked in S3). Scores platform (no separate platform recorded).
- **Raw-score triage, adapted BF16 (S4 fit) (S4, rtx3090_server)**. B1 J/tile (Jetson-only measurement). B1 p50 (ms), B1 p95 (ms), B1 tiles/s, Peak memory (server triage runtime not benchmarked in S4). Scores platform (no separate platform recorded).
- **Raw-score triage, vLLM W4A16 (S4 fit) (S4, rtx3090_server)**. B1 J/tile (Jetson-only measurement). B1 p50 (ms), B1 p95 (ms), B1 tiles/s, Peak memory (server triage runtime not benchmarked in S4). Scores platform (no separate platform recorded).
- **Adapted BF16, eager (A100 spot check) (S5, colab_a100_sm80)**. B1 J/tile (Jetson-only measurement). Macro-F1, Hazard recall, Uniform ECE, S0 saved, S0 missed floods, Two-threshold saved, Two-threshold missed floods, Macro-F1 CI low, Macro-F1 CI high, Hazard recall CI low, Hazard recall CI high, Uniform ECE CI low, Uniform ECE CI high, S0 saved CI low, S0 saved CI high, S0 missed floods CI low, S0 missed floods CI high, Two-threshold saved CI low, Two-threshold saved CI high, Two-threshold missed floods CI low, Two-threshold missed floods CI high (not measured: a second val_eval read is outside S5). Scores platform (no separate platform recorded).

## Figures

- [Macro-F1 versus latency by platform](figures/macro_f1_vs_latency.png)
- [Downlink saved versus missed floods](figures/downlink_vs_missed_floods.png)
- [Jetson latency and energy](figures/jetson_latency_energy.png)
