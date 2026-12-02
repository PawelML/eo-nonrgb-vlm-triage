# ADR-0003 — Quantization and tile preparation for the adapted model

**Status:** Accepted for Gate S2 (2026-12-02). Every recipe was fixed and checked on `cal_fit`
before its single `val_eval` read; Macro-F1 is 0.671–0.674 and ECE 0.030–0.037 for every row. Spec and full decision log:
[`docs/specs/s2-quantization.md`](../specs/s2-quantization.md); evidence in `artifacts/s2/`.

## 1. Serving runtime: vLLM through basal's own media path

- The basal eager engine has no W4A16 kernel, and its FP8/INT8 graph modes take no images, so the
  quantized rows are served by vLLM 0.31.0 through basal's `--mode vllm --media on` path. The
  readout is unchanged: one forward, option-code log-probabilities at the answer position.
- Engine drift is measured on its own before any quantized row: vLLM BF16 against the S1 eager
  reference on the 738 `cal_fit` check tiles flips 0.95% of argmaxes (limit 2%, fixed in advance),
  RMSE 0.052, mean KL 6.9e-4.
- The two engines are not interchangeable for the triage metric: on `val_eval`, vLLM BF16 lowers
  flood-hazard recall by 0.9 pp (tile-level 95% CI −1.6 to −0.3) at unchanged Macro-F1. This is
  reported, not repaired here; Gate S3 recalibrates every row on `cal_fit`.

## 2. W4A16 on the RTX 3090 (Ampere, no native FP8)

- **Recipe:** GPTQ, symmetric INT4 weights, group 128, static activation ordering, dampening 0.01,
  decoder `Linear` layers only (258); vision and audio towers, projectors, the per-layer-embedding
  path and `lm_head` stay BF16. Copied from the sibling project, which selected GPTQ over RTN (19×
  lower KL) on the same base model. Built with llm-compressor 0.15.0; served by Marlin.
- **Calibration data:** 256 `cal_fit` tiles (seeded, stratified); the other 738 `cal_fit` tiles
  are the check set, so no parity check is scored on tiles that calibrated the quantizer.
- **Check before `val_eval`:** W4A16 against vLLM BF16 on the check tiles: 0.54% flips (limit 5%,
  fixed in advance), RMSE 0.059, mean KL 7.8e-4, accuracy unchanged (0.7317).

| Row (`rtx3090_server`, batch 1, Rule 1 cold) | p50 ms | p95 ms | p99 ms | tiles/s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| S1 eager BF16 (`adapted_bf16`) | 196.2 | 199.9 | 203.0 | 5.08 | 15.5 |
| vLLM BF16 (`vllm_bf16`) | 112.0 | 115.9 | 117.9 | 8.82 | 18.05* |
| vLLM W4A16 (`vllm_w4a16`) | 106.9 | 111.1 | 113.1 | 9.30 | 12.69* |
| vLLM W4A16 + GPU tile prep (`vllm_w4a16_fused`) | 92.6 | 94.3 | 96.8 | 10.71 | 12.69* |

\* vLLM worker peak including an explicit 2 GiB KV pool; not directly comparable with the eager
peak. W4A16 saves 5.4 GiB but only 4.6% latency: batch-1 prefill of about 490 tokens is not
weight-bandwidth bound.

**Decision:** W4A16 GPTQ is the RTX 3090 low-memory row and the starting recipe for the 16 GB
Jetson (Gate S4). Its quantization drift on `val_eval` is small (1.0% flips against vLLM BF16), but
its total drift against S1 eager lowers hazard recall by 1.3 pp (CI −2.3 to −0.6), which Gate S3
must address in calibration.

## 3. FP8 on the Colab L4 (Ada SM 8.9)

- **Recipe:** vLLM online FP8 (per-tensor weight scales computed at load, dynamic activation
  scales; no `cal_fit` calibration, no FP8 checkpoint upload). vLLM applies it to 502 linear layers
  including the vision and audio towers, a wider scope than the W4A16 recipe; recorded as a
  difference, not equalized. On the L4 it runs on native FP8 tensor cores
  (`CutlassFP8ScaledMMLinearKernel`); on the RTX 3090 the same flag only gives weight-only Marlin.
- **Same weights:** the merged model rebuilt on the VM from the public base and the S1 adapter is
  file-identical to the local snapshot (9 of 9 files).
- **Checks before `val_eval`:** L4 vLLM BF16 vs S1 eager 0.95% flips (limit 2%); FP8 vs L4 vLLM
  BF16 1.90% flips, mean KL 2.7e-3 (limit 5%). On `val_eval` FP8 flips 2.5% against L4 vLLM BF16;
  hazard-recall change against S1 eager −0.6 pp (event CI −1.5 to 0.0).
- **Run-to-run noise:** vLLM on the L4 is not deterministic across processes (same inputs: up to
  1 flip in 738 for BF16, 7 for FP8); on the RTX 3090 it is. L4 drift figures include this noise.

| Row (`colab_l4_sm89`, batch 1, Rule 1 cold) | p50 ms | p95 ms | p99 ms | tiles/s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager BF16 (`l4_eager_bf16`) | 418.5 | 425.0 | 427.7 | 2.39 | 15.5 |
| vLLM BF16 (`l4_vllm_bf16`) | 166.7 | 172.0 | 174.7 | 5.92 | 18.03* |
| vLLM FP8 (`l4_vllm_fp8`) | 173.3 | 179.9 | 182.3 | 5.68 | 13.95* |
| vLLM BF16 + GPU tile prep | 140.8 | 143.4 | 144.0 | 7.10 | 18.03* |
| vLLM FP8 + GPU tile prep | 147.5 | 151.7 | 160.4 | 6.67 | 13.95* |

\* including the 2 GiB KV pool.

**Decision:** FP8 is the L4 low-memory row (−4.1 GiB) but not a speed-up: at batch 1 it is 4%
slower than BF16 (not profiled; dynamic activation quantization is the likely cost). Per tile, the
L4 is about 1.6× slower than the RTX 3090 on the same software (vLLM BF16 166.7 vs 112.0 ms;
eager 418.5 vs 196.2 ms is 2.1×). For a server deployment the RTX 3090 W4A16 row with GPU tile prep
is the fastest measured (92.6 ms, 10.7 tiles/s).

## 4. Tile preparation: a fused Triton kernel on the vLLM path

- **Profile and pre-registered rule** (≥ 10% of end-to-end time, fixed before profiling): the CPU
  preparation (false colour 1.9 ms, PNG encode 6.9 ms, request and decode 2.5 ms, processor
  4.8 ms) is 7.6% of the eager path but 15.0% of the vLLM W4A16 path, because vLLM halves the model
  time. Kernel warranted for the vLLM path.
- **Kernel:** a new Triton kernel builds the Sentinel-1 dB false-colour composite from the linear
  tile on the GPU, following NumPy's arithmetic exactly; the sibling's bit-exact Gemma 4
  resize/rescale/patch kernels (copied, commit e292235) produce the model's `pixel_values`. The
  engine receives the composite as the image basal would have decoded, so the PNG round trip
  disappears; text processing and the model are unchanged.
- **Parity (Rule 2):** composite bit-identical on every `cal_fit` and `val_eval` tile (163 M
  pixels); `pixel_values` bitwise equal to the processor's on every tile, both with float32 output
  (plan criterion `max_abs_error ≤ 1e-3`: measured 0.0) and with the served BF16 output; logits identical
  (max abs difference 0.0) to `vllm_w4a16` on all 2,488 `cal_fit` + `val_eval` tiles.
- **Speed:** preparation 19.3 → 0.85 ms p50, 22× (1.11 ms, 17×, with the host copy vLLM needs);
  48 µs of GPU kernel time per tile (Nsight Systems); DRAM traffic 2.2 MB per tile against 76.8 MB
  for an unfused PyTorch GPU implementation (Nsight Compute, 35×); end to end −13.4% p50, +15%
  tiles/s.

**Decision:** serve the vLLM rows with the fused preparation (`run_vllm.py --prep fused`). It
changes latency only; S3 inputs are unaffected.

## 5. Data hygiene

| Step | Splits read |
| --- | --- |
| GPTQ calibration | `cal_fit`, 256 calibration tiles |
| Engine, quantization and prep checks before `val_eval` | `cal_fit`, 738 check tiles |
| Tile-prep profile and kernel timing | `cal_fit` inputs |
| Kernel pixel parity | `cal_fit` and `val_eval` inputs (no labels) |
| Logits for Gate S3 | `cal_fit` and `val_eval`, read once per finished row |

`train_adapt` is not read in S2. No threshold, recipe or runtime was chosen on `val_eval`.
