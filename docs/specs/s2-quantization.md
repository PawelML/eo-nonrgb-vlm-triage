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
| `l4_bf16` | `colab_l4_sm89` | to be fixed in phase 2 | BF16 | S1 eager (platform + engine drift) |
| `l4_fp8` | `colab_l4_sm89` | to be fixed in phase 2 | FP8 | `l4_bf16` |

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

- [ ] `vllm_bf16` engine-drift check and `vllm_w4a16` parity, Rule-1 timing, peak memory,
      `cal_fit` + `val_eval` logits (`rtx3090_server`)
- [ ] `l4_bf16` and `l4_fp8` rows (`colab_l4_sm89`), every VM stopped
- [ ] tile-prep profile and kernel decision
- [ ] `artifacts/s2/` scored by `eo_triage.eval.scoring` beside S1; ADR-0003; quality checks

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
