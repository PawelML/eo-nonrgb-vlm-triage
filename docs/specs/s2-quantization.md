# S2 — Cross-architecture quantization and tile-prep profile

Gate `S2` of [`docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md). Input: the merged S1 model
(`/data/eo-nonrgb-vlm-triage/models/eo-s1-lora-f1`, verified against `artifacts/s1/merge_parity.json`).
Output: quantized variants with Rule-1 timing, peak memory, logit parity and `cal_fit` + `val_eval`
logits for Gate `S3`, and a data-backed tile-prep decision. Decisions are recorded in
`docs/adr/0003-quantization-and-prep.md`.

## Split use

- `cal_fit` (994 tiles) is split once, seeded and stratified by label, into **256 GPTQ calibration
  tiles** and **738 check tiles**. Quantizer calibration reads only the 256; parity checks made
  before any `val_eval` read use only the 738, so no check is scored on the tiles that calibrated
  the quantizer. All 994 `cal_fit` logits are still saved for S3.
- `val_eval` is read once per finished variant, after its recipe and runtime are frozen, to save
  logits and parity. Nothing is chosen on it.
- `train_adapt` is not read.

## Rows

| Row | Platform | Runtime | Weights | Reference for parity |
|---|---|---|---|---|
| `adapted_bf16` (S1) | `rtx3090_server` | basal eager | BF16 | — |
| `vllm_bf16` | `rtx3090_server` | vLLM 0.31.0 (basal media path) | BF16 | S1 eager (engine drift) |
| `vllm_w4a16` | `rtx3090_server` | vLLM 0.31.0, Marlin | GPTQ W4A16 | `vllm_bf16` (quantization drift) and S1 eager (total) |
| `vllm_w4a16_fused` | `rtx3090_server` | as `vllm_w4a16`, GPU tile prep (phase 3) | GPTQ W4A16 | `vllm_w4a16` (prep drift) and S1 eager (total) |
| `l4_eager_bf16` | `colab_l4_sm89` | basal eager (the S1 engine) | BF16, merged model rebuilt on the VM | S1 eager (platform drift) |
| `l4_vllm_bf16` | `colab_l4_sm89` | vLLM 0.31.0 | BF16 | `l4_eager_bf16` (engine drift) and S1 eager |
| `l4_vllm_fp8` | `colab_l4_sm89` | vLLM 0.31.0, online FP8 | FP8 weights, dynamic activation scales | `l4_vllm_bf16` (quantization drift) and S1 eager |

Engine drift and quantization drift are reported separately: each runtime's BF16 output is compared
with the S1 eager reference before a quantized row on that runtime is scored.

## Phase 1 — W4A16 on the RTX 3090

Code reused from the sibling `basal-omni-inference-opt` (commit `e292235`, Apache-2.0, same author),
named in each file header: the GPTQ recipe, the BF16 ignore list and the Gemma 4 KV-sharing hook
(`build_w4a16.py`), the processor-capture approach for calibration inputs
(`build_w4a16_calibration.py`), and the vLLM worker memory RPCs (`vllm_metrics.py`).

1. `build_w4a16_calibration.py` (main env): split `cal_fit`, capture the 256 tiles' model inputs
   from the pinned eager server's own processor call, save them under `/data`, commit a manifest
   (`artifacts/s2/w4a16_calibration.json`) with both ID lists and the inputs' SHA-256.
2. `build_w4a16.py` (`venv-quant`: llm-compressor 0.15.0, compressed-tensors 0.20.1): GPTQ W4A16,
   symmetric INT4, group 128, static act-order, dampening 0.01; decoder `Linear` layers only; vision
   and audio towers, projectors, PLE path and `lm_head` stay BF16.
3. `run_vllm.py` (`venv-vllm`: vLLM 0.31.0): option-code log-probabilities from basal's vLLM media
   path, in-process, one tile per call. Modes: `--check` (the 738 check tiles), `--logits`
   (all of `cal_fit`, then `val_eval` once), `--time` (Rule 1 in a fresh process, cache-cold).
4. Gates before `val_eval`: `vllm_bf16` vs S1 eager on the check tiles, then `vllm_w4a16` vs
   `vllm_bf16` on the same tiles. A runtime whose BF16 drift flips more than 2% of check tiles, or a
   recipe that flips more than 5%, is investigated before any `val_eval` read (thresholds fixed here,
   before any number exists).

Rule 1 for vLLM: `LLM.generate` returns only after the engine's output is on the host, so the
host-side `perf_counter` boundaries are synchronized; the scope matches the eager row (linear tile →
false colour → PNG → processor → forward → readout). Every timed tile is a distinct `val_eval` tile
in a fresh process, so no image is served from vLLM's multimodal or prefix cache. Peak memory is
read inside the vLLM worker (`torch.cuda.max_memory_allocated`, reset after start-up) with an
explicit 2 GiB KV pool instead of vLLM's 0.90 reservation.

## Phase 2 — L4 BF16 and FP8 (Colab, cap 30 units)

Planned in detail after phase 1. Order: rebuild the merged model on the VM from the public base plus
the S1 fp32 adapter and compare checksums; BF16 row; FP8 row with scales from the 256 calibration
tiles only (static) or dynamic scaling. FP8 tool order: vLLM (FP8 Marlin/CUTLASS path, needs SM 8.9)
or the eager engine's torchao FP8; the first that installs on the VM's stack is used.

## Phase 3 — tile-prep profile

`nsys` breakdown on the RTX 3090 of: dB scaling and false colour, PNG encode, processor (decode,
resize, normalise), and the model forward, against the full per-tile time. Triton kernel only if
prep is a material share (decision rule fixed before profiling: ≥ 10% of p50 end-to-end time).

## Exit checks

- [x] `vllm_bf16` engine-drift check and `vllm_w4a16` parity, Rule-1 timing, peak memory,
      `cal_fit` + `val_eval` logits (`rtx3090_server`)
- [x] `l4_eager_bf16`, `l4_vllm_bf16` and `l4_vllm_fp8` rows (`colab_l4_sm89`), every VM stopped
- [x] tile-prep profile and kernel decision (kernel built: `vllm_w4a16_fused`)
- [x] `artifacts/s2/` scored by `eo_triage.eval.scoring` beside S1; ADR-0003; quality checks

## Decision log

- 2026-12-02 decision: Runtime for W4A16 is vLLM 0.31.0 through basal's own vLLM media path, as in the sibling project; the basal eager engine has no W4A16 GPTQ kernel. Its BF16 output is checked against the S1 eager reference first (rows table above). (The sibling measured this path working with a compressed-tensors W4A16 Gemma 4 checkpoint and Marlin kernels.)
- 2026-12-02 decision: Separate environments on `/data`, created from the sibling's uv cache by hardlink (no extra disk): `venv-vllm` (vLLM 0.31.0, torch 2.13.0 cu130) and `venv-quant` (llm-compressor 0.15.0 pins copied from the sibling's frozen environment). The main environment is unchanged. (vLLM and llm-compressor pin torch versions that differ from the eager engine's.)
- 2026-12-02 decision: Only the GPTQ recipe is built, not the sibling's three-recipe comparison. The sibling selected GPTQ over RTN and GPTQ-with-BF16-edges on the same base model by KL to BF16 (RTN had 19× the KL); /data has 21 GB free, room for one 10 GB build. If GPTQ fails the 5% flip check, RTN is built next as the fallback. (Saves disk and an hour of GPU time without choosing on `val_eval`.)
- 2026-12-02 decision: `cal_fit` split 256 calibration / 738 check tiles, seed 20261202, stratified by label; the 256 match the sibling's calibration count. (The 9 `major_flood` tiles are split proportionally, about 2 into calibration.)
- 2026-12-02 finding: GPTQ W4A16 build from the 256 `cal_fit` calibration tiles (`artifacts/s2/w4a16_build.json`, commit 5f78ad7, `rtx3090_server`): 258 decoder linears quantized, every decoder attention module saw exactly 2.0 passes per sample, 189 s, 17.5 GiB peak during calibration, 10.11 GB on disk (BF16 merged: 15.99 GB). vLLM serves it with `MarlinLinearKernel` (`CompressedTensorsWNA16`).
- 2026-12-02 finding: Engine drift, vLLM BF16 vs S1 eager on the 738 check tiles: max 0.186, RMSE 0.052, mean KL 6.9e-4, p99 KL 4.1e-3, 7 flips (0.95%), under the 2% limit (`artifacts/s2/vllm_bf16_check.json`). Accuracy on these tiles 0.7317 vs eager 0.7304.
- 2026-12-02 finding: Quantization drift, vLLM W4A16 vs vLLM BF16 on the same tiles: max 0.250, RMSE 0.059, mean KL 7.8e-4, p99 KL 7.3e-3, 4 flips (0.54%), under the 5% limit (`artifacts/s2/vllm_w4a16_check.json`). Accuracy 0.7317, equal to vLLM BF16. GPTQ stands; RTN is not built.
- 2026-12-02 deviation: The first W4A16 check run recorded a `-dirty` commit because the BF16 check artifact was not yet committed, and the second because the first run's output was still untracked. Both reruns gave bit-identical parity; only the clean third run is committed. Runs that write into `artifacts/` are now followed by a commit before the next run starts.
- 2026-12-02 finding: RTX 3090 rows, Rule 1 cold, batch 1, from the linear tile (`artifacts/s2/*_timing.json`): vLLM BF16 p50 / p95 / p99 112.0 / 115.9 / 117.9 ms, 8.82 tiles/s, worker peak 18.05 GiB; vLLM W4A16 106.9 / 111.1 / 113.1 ms, 9.30 tiles/s, 12.69 GiB (S1 eager BF16: 196.2 ms p50, 5.08 tiles/s, 15.5 GiB). W4A16 cuts memory by 5.4 GiB against vLLM BF16 but latency only by 4.6%: batch-1 prefill of about 490 tokens is not weight-bandwidth bound, as in the sibling project. The vLLM peak includes the explicit 2 GiB KV pool, so it is not directly comparable with the eager peak.
- 2026-12-02 finding: `val_eval` read once per row (`vllm_bf16`, `vllm_w4a16`), unscored diagnostics from `score_s2.py` in a scratch directory: flips vs S1 eager 15/1494 (vLLM BF16) and 24/1494 (W4A16); W4A16 vs vLLM BF16 15/1494. Hazard recall paired against S1 eager: −0.9 pp [−1.6, −0.3] (vLLM BF16) and −1.3 pp [−2.3, −0.6] (W4A16), tile-level; Macro-F1 within noise. The engine change alone lowers hazard recall measurably; reported, repair is S3 work.
- 2026-12-02 decision: FP8 on the L4 uses vLLM's online FP8 (`quantization="fp8"`, per-tensor weight scales computed at load, dynamic activation scales), so no `cal_fit` calibration is needed and no 10 GB FP8 checkpoint has to be uploaded. A local smoke run (16 check tiles, no artifact) showed vLLM quantizes 502 linear layers this way, including the vision and audio towers (unlike the W4A16 recipe, which keeps them BF16); on the RTX 3090 it falls back to weight-only Marlin FP8, so only the L4 row is a native-FP8 measurement.
- 2026-12-02 decision: The L4 VM gets this repository at a clean commit (with `.git`), the `cal_fit` + `val_eval` tiles (1.1 GB), and the S1 adapter (143 MB). It rebuilds the merged model from the public base and compares it file by file and per tensor with the local snapshot. Rows: `l4_eager_bf16` (S1 engine), `l4_vllm_bf16`, `l4_vllm_fp8`; driver `benchmarks/colab/s2_l4_vm.sh`. Outputs go outside the repository copy, so every run records a clean commit.
- 2026-12-02 finding: Tile-prep profile on `cal_fit` (Rule 1, 200 timed tiles), share of end-to-end time spent on preparation (false colour + PNG + request + decode + processor): eager BF16 engine 7.6% of the mean (`artifacts/s2/tile_prep_profile.json`), vLLM W4A16 15.0% of the mean and 14.8% of the p50 (`tile_prep_profile_vllm_w4a16.json`). The rule fixed before profiling (≥ 10%) is met on the vLLM path, the deployment path, and not on the eager one: vLLM halves the model time, so the unchanged 15–16 ms of CPU preparation doubles its share. PNG encode (6.9 ms) and the processor (4.8 ms) are the largest parts.
- 2026-12-02 decision: Kernel built for the vLLM path. A new Triton kernel (`eo_triage.prep.sar_composite`) builds the dB false-colour composite on the GPU, following NumPy's arithmetic exactly (float64 `log10`, IEEE float32 division, round-half-to-even); the sibling's bit-exact Gemma 4 resize/rescale/patch kernels are copied (`gemma4_image_prep.py`, `resample_weights.py`, header names commit e292235). The engines receive the composite as the PIL image basal would have decoded (no PNG), and the image processor class's `__call__` is swapped for the kernels (`eo_triage.prep.fused`; `run_vllm.py --prep fused`). Model, prompt and text processing are unchanged, so the claim to check is identity, not closeness.
- 2026-12-02 finding: Kernel parity on every tile of both splits (inputs only, `artifacts/s2/tile_prep_kernel.json`): composite 0 mismatching pixels of 163 M; BF16 `pixel_values`, position IDs and soft-token counts bitwise equal to the processor's on all 994 `cal_fit` and 1494 `val_eval` tiles (max abs error 0.0019 against the float32 processor output is BF16 rounding, the same the server applies). Rule-1 timing on 200 `cal_fit` tiles: reference CPU prep 17.4 ms p50, fused 0.80 ms p50 with BF16 output on the GPU (21×) and 1.03 ms with output copied to the host as vLLM needs (16×). Nsight Systems: 27.7 + 5.5 + 15.0 µs of GPU time per tile for the composite, horizontal and vertical/patch kernels (`tile_prep_kernel_nsys.json`); the rest of the 0.8 ms is transfers and host overhead.
- 2026-12-02 finding: `vllm_w4a16_fused` end to end (`rtx3090_server`, Rule 1 cold): p50 / p95 / p99 92.6 / 94.3 / 96.8 ms, 10.71 tiles/s, vs 106.9 / 111.1 / 113.1 ms and 9.30 tiles/s for `vllm_w4a16` (−13.4% p50, +15% throughput); worker peak memory unchanged (12.69 GiB). Logits identical (max abs difference 0.0) to `vllm_w4a16` on the 738 check tiles and on all `cal_fit` and `val_eval` tiles; `val_eval` read once for this row. The kernel changes latency only, not any S3 input.
- 2026-12-02 deviation: The Colab L4 assignment failed with "Service Unavailable" three times (15:15–15:31). A background retry obtained it at 15:48. Single-file uploads of the 143 MB adapter and the 1.1 GB tile archive were rejected by the session API, and the retry script's exit check was masked by a pipe, so the VM driver started without inputs and stopped at extraction (no GPU work; output kept on the VM as `out.failed1`). Inputs are now uploaded as 40 MB chunks, reassembled and SHA-256-checked on the VM before the driver is relaunched; billing continued meanwhile (about 2.3 CCU/h) rather than giving up the scarce L4.
- 2026-12-02 finding: Plan criterion `max_abs_error ≤ 1e-3`: with float32 output the kernels are bitwise equal to the processor's float32 `pixel_values` on every `cal_fit` and `val_eval` tile (max abs error 0.0; `tile_prep_kernel.json`, commit c0d1781); the served BF16 output is bitwise equal to the processor output cast to BF16. Nsight Compute, 5 `cal_fit` tiles (`artifacts/s2/tile_prep_dram.json`): an unfused PyTorch GPU implementation of the same preparation launches 47 kernels and moves 76.8 MB of DRAM traffic per tile (355 µs GPU time under replay); the fused path 3 kernels and 2.2 MB (66 µs): 35× less DRAM traffic. The composite's output stays in L2 (0 DRAM write bytes). Host copies are not kernels and are not in these byte counts.
- 2026-12-02 deviation: The CPU reference preparation timed 17.4 ms p50 in the first kernel run and 20.7 ms in the float32-parity rerun; both overlapped the Colab chunk uploads (base64 encoding on the CPU). The kernel timing is rerun once the uploads end, and that run is the one reported.
- 2026-12-02 finding: Kernel timing rerun on a quiet workstation (load average 0.35, commit 97d9859, `tile_prep_kernel.json`), the reported run: reference CPU prep p50 / p95 / p99 19.3 / 26.6 / 29.3 ms; fused with BF16 output on the GPU 0.85 / 1.15 / 1.22 ms (22× by mean); fused with host output 1.11 / 1.42 / 1.54 ms (17×). Parity again bitwise on both splits. The CPU reference varies by about ±10% between runs (17.4–20.7 ms); the fused path by under 10%.
- 2026-12-02 finding: L4 run (Colab, `colab_l4_sm89`, NVIDIA L4, driver/CUDA/torch versions in each artifact; repository commit 97d9859 on the VM, clean): the merged model rebuilt on the VM from the public base and the S1 adapter is file-identical to the local snapshot (9 of 9 files, SHA256SUMS digest cdc4dcf8…; `artifacts/s2/l4/merged_rebuild.json`), so every L4 row measures the same weights as the RTX 3090 rows.
- 2026-12-02 finding: Checks before `val_eval` on the L4: vLLM BF16 vs S1 eager 0.95% flips (limit 2%); vLLM online FP8 vs L4 vLLM BF16 1.90% flips, mean KL 2.7e-3 (limit 5%). vLLM selected `CutlassFP8ScaledMMLinearKernel`, i.e. native FP8 tensor cores, unlike the Marlin weight-only fallback on the RTX 3090.
- 2026-12-02 finding: L4 Rule 1 (batch 1, cold): eager BF16 418.5 ms p50, 2.39 tiles/s, 15.5 GiB; vLLM BF16 166.7 / 172.0 / 174.7 ms, 5.92 tiles/s, 18.03 GiB; vLLM FP8 173.3 / 179.9 / 182.3 ms, 5.68 tiles/s, 13.95 GiB (vLLM peaks include the 2 GiB KV pool). Native FP8 saves 4.1 GiB but is 4% slower than BF16 at batch 1; likely cause (not profiled): the per-call dynamic activation quantization adds work that a ~490-token batch-1 prefill does not repay. With the fused tile prep: BF16 140.8 ms (−15.5%), FP8 147.5 ms (−14.9%).
- 2026-12-02 finding: vLLM on the L4 is not deterministic across processes: the same 738 check tiles with the same reference prep, scored in the check process and again in the logits process, differ by up to 0.125 (BF16, 1 flip) and 0.333 (FP8, 7 flips); on the RTX 3090 the same comparison is exactly zero for both vLLM rows. The fused-prep checks on the L4 (0.54% and 0.95% flips against the reference-prep check logits, 0 composite mismatches, 738 kernel calls each) are within this noise; the bitwise identity of the kernel output was established on the RTX 3090. Cause not investigated (no L4 time left in this run); L4 drift figures carry this run-to-run noise.
- 2026-12-02 finding: Scored on `val_eval` beside S1 (`artifacts/s2/comparison.json`, commit 86ce1f1): Macro-F1 is 0.671–0.674 for every row (all paired CIs include 0). Hazard recall against S1 eager, event-cluster CIs: vLLM BF16 −0.9 pp [−2.0, −0.3], W4A16 −1.3 pp [−2.5, −0.5] (both exclude 0); L4 eager +0.2 pp [0.0, +0.8], L4 vLLM BF16 −0.5 pp [−1.6, +0.6], L4 FP8 −0.6 pp [−1.5, 0.0] (include 0). ECE 0.030–0.037 for every row, no significant change. FP8 vs L4 vLLM BF16 flips 2.5% of `val_eval` tiles (part of which is the L4 run-to-run noise above), W4A16 vs vLLM BF16 1.0%.
- 2026-12-02 finding: Colab spend for S2: 4.86 compute units (balance 200.00 → 195.14), cap 30; one L4 session from 15:48 to 17:57, stopped with `colab stop`, `Active assignments: 0` verified. About 1 unit went to the two failed starts (upload size limit, git ownership on the root-owned checkout).
