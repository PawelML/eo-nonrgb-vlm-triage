# S4 — Physical Jetson deployment of the W4A16 triage model

Gate S4 of [`docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md). Runtime decision:
[ADR-0004](../adr/0004-jetson-edge-runtime.md) (written in this gate). The model is the S2 GPTQ
W4A16 checkpoint (`artifacts/s2/w4a16_build.json`, weights fitted on 256 `cal_fit` tiles), chosen
as the S4 candidate by the owner.

**Status:** done (2026-12-02). Exit checks below; soak thresholds partly missed and reported.

## Platform

- Jetson Orin NX 16 GB (SM 8.7), JetPack 6.2 (L4T 36.4.3), CUDA 12.6, TensorRT 10.3. Passively
  cooled (no fan).
- Power mode `40W` (`nvpmodel` id 4), read and recorded before every run, never changed;
  `MAXN_SUPER` is never used. No `sudo`, no `apt`, no clock or fan changes.
- Everything this gate creates on the board lives under `~/eo-s4`. Nothing outside it is written
  or deleted.
- Board-side scripts run with the board's Python 3.10.
- Every artifact written on the board records `"platform": "jetson_edge_verified"`, power mode,
  L4T, CUDA, TensorRT, engine file hashes and the reproduction command. Computations on the
  workstation from board scores (parity, fit, scoring) record `rtx3090_server` with
  `scores_platform: jetson_edge_verified`.

## Runtime and reuse

TensorRT-Edge-LLM **0.10.0** (git `71dd1bae032e70771265917ec74d3ff4cad07a10`, Apache-2.0), the
runtime the sibling project `basal-omni-inference-opt` validated for the same base model
(Gemma 4 E4B) on this board, with its four runtime patches. The patches and the code below are
copied into this repository with headers naming the source file and commit (owner rule,
2026-12-01):

- lossless compressed-tensors → AutoGPTQ repack and the Gemma 4 config translation;
- reduced output vocabulary of option codes, ONNX export, engine build;
- frozen model inputs (prompt split at the image placeholder, processor-resized image fed with
  `do_resize: false`, reference `input_ids`), the board runner, the Rule-1 bench and soak, the
  soak analysis and the memory summary.

Flow: repack and export on the workstation (separate environment
`/data/eo-nonrgb-vlm-triage/venv-edgellm`), build engines on the board, one prefill per tile, and
read the log-probabilities of the three option codes from the reduced vocabulary.

## Pre-declared limits (fixed 2026-12-02, before any board output)

**Parity** (reference: the same W4A16 weights on vLLM, S2 row `vllm_w4a16`, and the adapted BF16
eager row, S1):

1. *Tokenization*: the runtime's tokenizer plus image expansion reproduces the processor's
   `input_ids` for every frozen `cal_fit` and `val_eval` tile (exact).
2. *Smoke* (first 20 `cal_fit` tiles): mean KL(vLLM W4A16 ‖ Jetson) ≤ 0.01. On a miss, stop and
   diagnose before anything else.
3. *Full `cal_fit`* (994 tiles): top-1 flips against vLLM W4A16 ≤ 5%. Mean KL, p99 KL and the
   largest centred log-probability difference are reported against both references.
   `val_eval` parity is reported only after the frozen fit (below).

**Speed, energy, memory** (40W mode, idle board at start: load average < 1.5, junction
temperature ≤ 62 °C):

- Rule 1 at B = 1 and B = 4: 20 warm-up and 200 timed tiles, synchronized; p50, p95, p99 ms and
  tiles/s. Inputs are the first 100 `cal_fit` tiles, decoded once before timing.
- Energy: `VDD_IN` (INA3221, sysfs `in1_input` × `curr1_input`) sampled every 0.1 s, in the
  same process. Joules per tile = trapezoidal integral of `VDD_IN` over the timed loop divided
  by the timed tiles. Idle power over 30 s before the engines load is reported, together with
  the net figure above idle.
- Memory: model footprint = idle `MemAvailable` before the engines load minus the lowest
  `MemAvailable` during the run, minus the bench's pinned input images. The tegrastats RAM rise
  is reported beside it. The plan sets no target, so this is a number, not a pass/fail.

**30-minute soak:** B = 1, paced at **1 tile/s** (request k starts at t0 + k s), for 1,800 s,
using the cadence the owner approved for the sibling's paced soak. It starts from an idle board
at junction ≤ 62 °C. Thresholds, evaluated with the sibling's unchanged rules:

- memory slope ≤ 1 MB/min (least squares from minute 2 to the end) and growth ≤ 30 MB;
- p99 of the last 300 s within 10% of the first 300 s;
- no over-current event (`oc*_event_cnt` unchanged);
- every busy sample (GPU load ≥ 50%) at the 40W GPU clock cap.

The sibling missed the last two on this board at 40W, so a miss is expected and is reported as
measured. The below-cap diagnostic (governor ramp vs throttle) is reported without changing any
verdict.

**Test split** (one read):

- Jetson logits for all 994 `cal_fit` and 1,494 `val_eval` tiles. The `val_eval` file is hashed
  but not parsed until the Jetson row's frozen fit is committed.
- The frozen fit uses the S3 code unchanged (`fit_s3.py` procedure: centring, temperature, vector
  scaling rule, Clopper–Pearson thresholds at 5/2/1%, two-threshold policy with a 10% false-alarm
  cap), on `cal_fit` only.
- Headline variant: **raw** (uncorrected scores with `cal_fit` thresholds; owner decision after
  S3). The recalibrated variant is reported beside it.
- Exit check: `val_eval` Macro-F1 drop < 1.5 pp against adapted BF16 raw (0.671), with missed
  floods, ECE, and downlink saved under both policies.

## Exit checks

- [x] repack record (lossless), vocab map, export record, frozen inputs record
- [x] runtime build provenance and tokenization check on the board
- [x] smoke parity, full `cal_fit` parity
- [x] Rule-1 latency B = 1, B = 4; energy; memory
- [x] 30-minute paced soak and analysis (2 of 4 threshold groups missed, reported)
- [x] frozen Jetson fit committed, then the single `val_eval` pass
- [x] ADR-0004, artifacts README, quality checks, milestone report

## Decision log

- 2026-12-02 decision: Reuse the sibling's validated runtime path (TensorRT-Edge-LLM 0.10.0 and its four patches) instead of evaluating other runtimes first. Why: it is the only path proven on this board for this architecture, and it already fixed two Gemma correctness bugs. Fallbacks (llama.cpp ARM64 CUDA, vLLM ARM64) are considered only if the repack or parity fails.
- 2026-12-02 decision: Limits and soak thresholds above were fixed before any board output. The soak cadence (1 tile/s) follows the owner-approved paced soak of the sibling; a back-to-back soak is not part of this gate.
- 2026-12-02 decision: board-side helpers shared by the scripts (run, plugin env, 40W guard, hardware record, platform guard, VDD_IN rail, energy integral, tegrastats parser) live in `src/eo_triage/edge/board.py`. Why: the sibling's scripts import each other, which the import rule for board scripts (stdlib, numpy and `eo_triage.*` only) does not allow.
- 2026-12-02 decision: `bench_jetson.py` refuses to start unless the 1-minute load average is below 1.5 and the junction temperature is at most 62 °C (pre-declared conditions). `--skip-idle-check` exists for scratch runs only, and the artifact records whether the check was enforced. Energy (VDD_IN, 0.1 s, idle window before the load, timed-loop integral) is computed in both latency and soak modes; the soak thresholds are unchanged.
- 2026-12-02 deviation: `summarize_jetson_memory.py` drops the sibling's 4.5 GB target and its pass/fail field, because this gate sets none. The footprint is reported as a number, with the tegrastats RAM rise beside it.
- 2026-12-02 question (to check on the board before the first run, read-only): the code assumes the device-tree model string contains "Orin", the junction zone has type `tj-thermal`, and the VDD_IN rail is found under `/sys/bus/i2c/drivers/ina3221`. Each lookup fails closed (an error, not a guess) if the name differs.
- 2026-12-02 finding: frozen inputs for 994 `cal_fit` + 1,494 `val_eval` tiles (`artifacts/s4/jetson_inputs.json`): every tile 768 × 768, 280 image tokens, at most 487 input tokens, option IDs equal to the first three codes, every image round-trips through the processor. The run started at 188a39b and recorded 7632334 (the commit was read at the end); no file it uses differs between the two. No forward pass, no labels written.
- 2026-12-02 decision: the reduced output vocabulary is basal's 255 option codes, identical to the sibling's map (same tokenizer SHA-256); the triage options are its first three codes, so the softmax over them is exact. Why: the sibling's export path and patch 0001 (top-K 256) are validated for this map.
- 2026-12-02 finding: the lossless repack passes the sibling's checks unchanged (258 modules; codes equal under both unpackers, FP16 scales exact, `int4_gptq`, offset 0). The first run recorded a dirty tree (untracked records of parallel runs), so it was rerun from a clean commit and the two outputs compared byte for byte.
- 2026-12-02 finding: board checks (read-only) before the first run: device-tree model "NVIDIA Jetson Orin NX Engineering Reference Developer Kit Super", junction zone `tj-thermal` (49.7 °C), INA3221 labels VDD_IN / VDD_CPU_GPU_CV / VDD_SOC, `nvpmodel -q` 40W (4), load 0.03, Python 3.10.12, three `oc*_event_cnt` counters. The question above is resolved.
- 2026-12-02 decision: the runtime binaries are the sibling's user-space build on the board (`~/basal-b4/trt-edgellm-0.10.0/build`), used read-only and never rebuilt. Its source tree is at the same commit (71dd1bae) with a byte-identical patch diff (SHA-256 of `git diff` dee4ccc5… on both trees, our `patches/` applied to a fresh checkout), and every source file predates `llm_inference`, the pybind module and `libedgellmCore.a`. The plugin library predates patch 0004, which only changes the ViT runner (not in the plugin). Every board record carries the binary paths and their SHA-256. Why: the brief's runtime step is the sibling's build and patches; rebuilding the same tree (CuTe-DSL kernels, pybind) would cost board time without changing a byte of the source. Engines, inputs, scores and logs are ours, under `~/eo-s4`.
- 2026-12-02 decision: the Jetson row goes through the S3 fit and scorer with options, not copies: `fit_s3.py --rows/--gate/--out` (the board row is `EXTRA_ROWS`), `score_s3.py --frozen/--frozen-two/--gate/--variant/--quantized/--headline/--f1-drop-rows`. Board score archives carry no labels; the new `scoring.load_aligned` takes labels from the lockfile by sample ID for them, so the `val_eval` board file is never rewritten or parsed before its fit is frozen. With the defaults, `fit_s3.py` and `--two-threshold` reproduce both committed S3 records exactly (all fields except commit and command). The S4 fit covers `adapted_bf16`, `vllm_w4a16` and `jetson_w4a16`, so the paired deltas and the ECE check have their references; `--variant raw` makes the headline the raw variant (owner decision), and the Macro-F1 drop check is raw vs raw `adapted_bf16` (< 0.015).
- 2026-12-02 finding: an independent read-only review (GPT 6.2 Sol, high effort) of the `val_eval` path, run before any board `val_eval` archive was opened, found that the parity check and the scorer would each parse the Jetson `val_eval` scores (two reads), that the parity guard accepted any committed `frozen_fit.json`, and that an incomplete two-threshold fit would only fail after the scores were loaded. It found no alignment, ordering or variant bug for well-formed archives.
- 2026-12-02 decision: `val_eval` parity is computed inside the single `score_s3.py` pass from the logits it already loaded (`--parity`), and `compare_jetson.py` refuses `val_eval`. Before any `val_eval` file is opened, the scorer checks row coverage of both frozen records, exact committed bytes of each, and explicit S4 output paths written once. The row assembler checks the engines against the committed build record and equal batch sizes. The board runner is not changed mid-run; its missing finite check on unused codes is covered by the scorer's finite/shape check on the three option columns. (Keeps the single read a property of the code, not of the operator.)
- 2026-12-02 finding: the first B = 1 bench start was refused by `bench_jetson.py`'s own precondition (junction 62.5 °C, limit 62.0 °C) a few seconds after the board-side wait loop read 61.97 °C; nothing was timed. The wait loop now asks for ≤ 60.5 °C on two consecutive 15 s readings before starting each run; the script's pre-declared check (≤ 62 °C) is unchanged. The refused log is kept on the board as `logs/bench_b1.refused-1.log`.
- 2026-12-02 finding: 30-minute paced soak (`jetson_soak.json`, `jetson_soak_analysis.json`; `jetson_edge_verified`, 40W; started 22:52 from an idle board, load 0.02, junction 60.3 °C): 1,801 tiles at 1.000 tiles/s, p50 549.6 ms, p99 569.7 ms; 18.2 J/tile (13.5 above idle), mean 18.2 W, junction max 75.6 °C. Verdicts against the pre-declared thresholds: p99 drift −0.08% (limit 10%) **met**; memory slope 1.39 MB/min (limit 1.0) and growth 41.4 MB (limit 30) **missed**; 4 over-current events in the loop (limit 0) **missed**; 918 of 4,870 busy GPU samples below the 1,173 MHz cap (minimum 612 MHz) **missed**. Below-cap diagnostic: every below-cap sample lies within 0.2 s of a request start (median 0.07 s) and none coincides with a new over-current event, which is the governor ramping up at each paced request rather than throttling. Memory: `MemAvailable` falls steadily over the whole run (about 2 MB/min, no plateau); the sibling's paced soak of the same runtime on this board grew 0.54 MB/min and passed. The cause is not isolated: the soak records system memory only, not the process RSS. Not rerun or tuned (verdicts stand as measured).
