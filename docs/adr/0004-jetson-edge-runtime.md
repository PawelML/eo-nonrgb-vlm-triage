# ADR-0004 — Jetson edge runtime

**Status:** Accepted for Gate S4 (2026-12-02). Spec, pre-declared limits and decision log:
[`docs/specs/s4-jetson.md`](../specs/s4-jetson.md). Evidence: [`artifacts/s4/`](../../artifacts/s4/README.md).
Platform: Jetson Orin NX 16 GB (SM 8.7), JetPack 6.2 / L4T 36.4.3, CUDA 12.6, TensorRT 10.3,
power mode `40W` (`nvpmodel` id 4), passively cooled. Every board record is `jetson_edge_verified`.

## Decision

Run the S2 GPTQ W4A16 model on the board with **TensorRT-Edge-LLM 0.10.0** (git `71dd1bae`,
Apache-2.0) plus the four patches in [`patches/trt-edgellm-0.10.0/`](../../patches/trt-edgellm-0.10.0/README.md):

- the S2 compressed-tensors checkpoint is repacked **losslessly** to the runtime's AutoGPTQ layout
  (258 modules; codes, FP16 scales and offsets checked equal), exported to ONNX on the workstation
  and built into two engines on the board (LLM: 230 s, visual: 113 s; 9.57 GB total);
- one prefill per tile; the output vocabulary is reduced to basal's 255 option codes and the
  triage decision reads the log-probabilities of the first three (exact softmax over the options);
- the tile is resized by the reference processor on the workstation side of the contract and fed
  with `do_resize: false`; the runtime's tokenizer and image expansion reproduce the processor's
  `input_ids` for every frozen `cal_fit` and `val_eval` tile.

The runtime binaries are a user-space build of that exact source and patch set (`git diff`
SHA-256 identical to this repository's patches applied to a fresh checkout). Nothing on the board
needed `sudo`, `apt`, or a power-mode change.

## Why this runtime

- It is the only runtime already proven on this board for the Gemma 4 E4B architecture; the
  patches fix two correctness issues (BPE merge order, per-layer-embedding rows for image
  placeholder tokens) that would otherwise change the scores.
- It accepts GPTQ INT4 weights directly, so the board runs the same quantized weights that were
  scored on the RTX 3090 with vLLM (S2), and parity can be measured against that row.
- Fallbacks named in the plan (llama.cpp ARM64 CUDA, vLLM ARM64) were to be considered only if
  the repack or parity failed. Neither did, so they were not evaluated; this ADR makes no claim
  about them.

## Result against the pre-declared limits

| Check (limit) | Result |
| --- | --- |
| Tokenization, every frozen tile (exact) | exact (`jetson_tokens.json`) |
| Smoke parity, first 20 `cal_fit`: mean KL vs vLLM W4A16 (≤ 0.01) | 0.00083, 1/20 flips — met |
| Full `cal_fit` top-1 flips vs vLLM W4A16 (≤ 5%) | 7/994 = 0.70%, mean KL 6.5e-4 — met |
| `val_eval` Macro-F1 drop vs adapted BF16 raw (< 1.5 pp) | 0.67119 vs 0.67141: 0.02 pp — met |
| `val_eval` missed floods at the 5% cap (Clopper–Pearson, `cal_fit` fit) | 1.6% — held |
| `val_eval` uniform ECE (raw scores) | 0.034 (reference 0.038) |
| Downlink saved, S0 / two-threshold policy (`val_eval`) | 24.0% / 54.6% (8.9% false alarms); 60% target missed, as accepted after S3 |

**Speed, energy, memory** (Rule 1: 20 warm-up + 200 timed, first 100 `cal_fit` tiles; idle board,
junction ≤ 62 °C at start):

| Batch | p50 / p95 / p99 | tiles/s | J/tile (net above idle) |
| --- | --- | --- | --- |
| 1 | 524.6 / 525.4 / 525.7 ms | 1.90 | 15.5 (13.0) |
| 4 | 2,344 / 2,350 / 2,352 ms per request | 1.70 | 18.3 (15.5) |

Batching does not help on this board: B = 4 is slower per tile than B = 1. Model footprint
(idle `MemAvailable` minus the lowest during the run, minus pinned inputs): **11.24 GB** of
16 GB. Idle board power 4.7 W; mean power under load 29.5 W. Engine load 29 s.

For scale: the same weights on vLLM on the RTX 3090 run at 106.9 ms p50 (S2), about 4.9× faster
than the board at B = 1.

**30-minute paced soak** (1 tile/s, 1,801 tiles, from an idle board): p99 drift −0.08% (met);
memory slope 1.39 MB/min and growth 41.4 MB (limits 1 MB/min and 30 MB, **missed**); 4
over-current events (**missed**); 918 of 4,870 busy GPU samples below the 40W clock cap
(**missed**; all within 0.2 s of a request start, the governor ramping up, not throttling).
18.2 J/tile, junction max 75.6 °C.

## Consequences

- The deployed edge row is the S2 W4A16 model unchanged, scored with raw (uncorrected)
  probabilities and thresholds fitted on `cal_fit` (owner decision after S3).
- The memory rise in the soak (about 41 MB in 30 minutes, steady) has no isolated cause. An
  orbit-length deployment needs a longer soak that records the process's own memory before
  anyone relies on it running for hours.
- About 1.9 tiles/s at 40W is the edge budget. A pass with more tiles needs a smaller vision
  input, a higher power mode (an owner decision; `MAXN_SUPER` is excluded), or a different model.
- The board holds the model with about 3 GB to spare; a second resident model would not fit.
- Over-current events: none during the B = 1 run (`oc3_event_cnt` 46,095 before and after);
  412 during the B = 4 run (46,095 → 46,507). The sibling project saw the same at 40W on this
  board; they are reported, not tuned away.
