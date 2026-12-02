# Gate S4 evidence — GPTQ W4A16 on the Jetson Orin NX 16 GB (40W)

Generated JSON, never hand-edited. Board records say `jetson_edge_verified` and carry the power
mode (`40W`, `nvpmodel` id 4), L4T, CUDA, TensorRT, engine hashes and the reproduction command.
Records computed on the workstation from board scores (parity, fit, scoring) say `rtx3090_server`
with `scores_platform: jetson_edge_verified`. Limits were fixed before any board output; decisions:
[ADR-0004](../../docs/adr/0004-jetson-edge-runtime.md); full log:
[`docs/specs/s4-jetson.md`](../../docs/specs/s4-jetson.md). No Colab units were used.

| File | Content |
| --- | --- |
| `w4a16_repack_autogptq.json` | lossless repack of the S2 compressed-tensors checkpoint to the runtime's AutoGPTQ layout (workstation) |
| `vocab_map.json` | reduced output vocabulary: basal's 255 option codes; the triage options are the first three |
| `w4a16_export.json` | ONNX export of the LLM and visual parts (workstation) |
| `jetson_inputs.json` | frozen model inputs for every `cal_fit` and `val_eval` tile (prompt split, processor-resized image, reference `input_ids`); no forward pass |
| `jetson_engines.json` | engine build on the board: commands, runtime binary hashes, engine file hashes, build times |
| `jetson_tokens.json` | runtime tokenizer + image expansion vs the processor's `input_ids`: exact for every frozen tile |
| `jetson_smoke20_cal_fit.json`, `parity_smoke20_cal_fit.json` | first 20 `cal_fit` tiles on the board, and parity against vLLM W4A16 (mean KL 0.00083, 1/20 flips; limit KL ≤ 0.01) |
| `jetson_cal_fit.json`, `parity_cal_fit.json` | all 994 `cal_fit` tiles; parity: 7/994 top-1 flips (0.70%; limit 5%), mean KL 6.5e-4 |
| `frozen_fit.json`, `frozen_two_threshold.json` | the S3 fit procedure on `cal_fit` for the Jetson row (S3 reference rows reproduced exactly), committed before `val_eval` was parsed |
| `jetson_val_eval.json` | all 1,494 `val_eval` tiles on the board (scores hashed, not parsed until the fit was committed) |
| `s4_eval.json` | the single `val_eval` pass: raw (headline) and recalibrated variants, both policies, bootstrap CIs, paired deltas against adapted BF16 raw, the pre-registered checks, and `val_eval` parity against vLLM W4A16 (reported only) |
| `jetson_bench_b1.json`, `jetson_bench_b4.json` | Rule-1 latency at B = 1 and B = 4 with energy (`VDD_IN`, 0.1 s) and the idle preconditions |
| `jetson_memory.json` | model footprint from the two bench runs |
| `jetson_soak.json`, `jetson_soak_analysis.json` | 30-minute soak at 1 tile/s and its threshold verdicts |

## `val_eval` results (1,494 tiles; raw scores, 5% cap, thresholds from `cal_fit`)

| Row | Logits from | Macro-F1 | ECE (uniform) | NLL | S0 policy: saved / missed | Two thresholds: saved / missed / false alarms |
| --- | --- | --- | --- | --- | --- | --- |
| Adapted BF16 (S1) | `rtx3090_server` | 0.671 | 0.037 | 0.595 | 23.4% / 1.8% | 54.5% / 1.8% / 9.1% |
| vLLM GPTQ W4A16 (S2) | `rtx3090_server` | 0.673 | 0.032 | 0.592 | 23.4% / 1.6% | 53.5% / 1.6% / 8.8% |
| **Jetson GPTQ W4A16** | `jetson_edge_verified` | **0.671** | **0.034** | **0.593** | **24.0% / 1.6%** | **54.6% / 1.6% / 8.9%** |

- Macro-F1 drop against adapted BF16 raw: 0.02 pp (limit < 1.5 pp) — **met**.
- ECE within 0.015 of the reference for both quantized rows — **met**.
- Every missed-flood cap held. The 60% downlink target is **missed** under both policies, as
  accepted by the owner after S3.
- `val_eval` parity against vLLM W4A16: 19/1,494 top-1 flips (1.27%), mean KL 6.0e-4; reported
  only (the pre-declared parity limit applies to `cal_fit`).

## Speed, energy, memory (Rule 1; idle board, junction ≤ 62 °C at start)

| Batch | p50 / p95 / p99 | tiles/s | J/tile (net above idle) |
| --- | --- | --- | --- |
| 1 | 524.6 / 525.4 / 525.7 ms | 1.90 | 15.5 (13.0) |
| 4 | 2,344 / 2,350 / 2,352 ms per request | 1.70 | 18.3 (15.5) |

Model footprint 11.24 GB (idle `MemAvailable` 14.04 GB before the engines load). Idle power
4.7 W; mean under load 29.5 W; engine load 29 s.

## Soak (1,800 s at 1 tile/s)

Started from an idle board (load 0.02, junction 60.3 °C). 1,801 tiles at 1.000 tiles/s; p50
549.6 ms, p99 569.7 ms (each paced request starts from a ramped-down GPU clock, so it is slower
than the back-to-back bench); 18.2 J/tile (13.5 above idle); mean 18.2 W; junction max 75.6 °C.

| Threshold (pre-declared) | Result | Verdict |
| --- | --- | --- |
| p99 drift, last vs first 300 s (≤ 10%) | −0.08% | met |
| Memory slope from minute 2 (≤ 1 MB/min) | 1.39 MB/min | **missed** |
| Memory growth (≤ 30 MB) | 41.4 MB | **missed** |
| Over-current events (none) | 4 (`oc3`) | **missed** |
| Busy GPU samples at the 40W cap (all) | 918 of 4,870 below (min 612 MHz) | **missed** |

Every below-cap sample falls within 0.2 s of a request start, and none coincides with a new
over-current event: the governor ramps up at each paced request; it is not thermal throttling.
The memory rise is steady over the whole run with no plateau. Its cause is not isolated, because
the soak records system memory only, not the process's own; the sibling project's paced soak of
the same runtime on this board grew 0.54 MB/min and passed.

## Reproduce

Each record's `command` field holds its exact command. Workstation side (separate environment
`/data/eo-nonrgb-vlm-triage/venv-edgellm`): repack, vocabulary map, export, frozen inputs. Board
side (Python 3.10, numpy only, in a checkout of this repository): `build_jetson.py`,
`run_jetson.py`, `bench_jetson.py`, `summarize_jetson_memory.py`, `analyze_jetson_soak.py`.
Workstation from board scores: `compare_jetson.py` (`cal_fit` only), `collect_jetson_row.py`,
`fit_s3.py --gate S4`, then one `score_s3.py --gate S4 --parity ...` pass.
