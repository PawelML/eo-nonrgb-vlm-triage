# Gate S5 — cross-platform summary, reproducibility spot checks, release audit

**Status:** active (draft plan brief `eo-s5`; phases 1–4 run inside an approved overnight window).
Fixed before any S5 output is generated.

## 1. Summary (`artifacts/summary/`)

One script, `benchmarks/scripts/build_summary.py`, reads **committed evidence files only** and
writes `summary.json`, `report.md` and the master figures. It loads no score archive, runs no
model and never reads `val_eval`. Every number in `summary.json` carries its source: the
repository-relative file, the JSON key path, and the file's SHA-256 at generation time. A test
fails if any value lacks a source, or if a source key does not resolve to that value.

**Rows** (each with its platform flag as recorded in the source):

| Row | Platform | Source gate |
|---|---|---|
| Spectral logistic, ResNet-18 (non-VLM baselines) | `rtx3090_server` | S0 |
| Unadapted BF16 (zero-shot) | `rtx3090_server` | S0 |
| Adapted BF16, eager | `rtx3090_server` | S1 |
| vLLM BF16, vLLM W4A16, W4A16 + Triton tile prep | `rtx3090_server` | S2 |
| Eager BF16, vLLM BF16, vLLM FP8 | `colab_l4_sm89` | S2 |
| Calibrated triage of adapted BF16 and W4A16 (both policies) | `rtx3090_server` | S3 |
| Jetson W4A16 (TensorRT-Edge-LLM) | `jetson_edge_verified` | S4 |
| Adapted BF16, eager (speed and agreement only) | `colab_a100_sm80` | S5 spot check |

**Columns** (blank, not estimated, when the source has none): `val_eval` Macro-F1 and its 95% CI;
hazard recall / missed-hazard rate; uniform ECE; downlink saved and missed floods under the S0
policy and the two-threshold policy (rows calibrated in S3/S4); p50 / p95 latency and tiles/s at
batch 1; peak GPU memory (server, Colab) or board RAM used (Jetson); joules per tile (Jetson only);
Colab compute units spent by the gate that produced the row.

A row measured on one platform and scored on another records both (`platform`,
`scores_platform`). The A100 row has no `val_eval` metrics: they would need a second read.

**Figures:** Macro-F1 vs. p50 latency per platform; downlink saved vs. missed floods for the
calibrated rows under both policies; one bar chart of latency and energy for the Jetson.

## 2. Reproducibility spot checks

| Check | Pass rule (fixed now) |
|---|---|
| Fresh clone, workstation: `ruff format --check`, `ruff check`, `mypy`, `pytest` | all pass |
| Fresh clone on the board at the same commit: `run_jetson.py --split cal_fit --limit 20` with the S4 engines | option log-probabilities bit-identical to `artifacts/s4/jetson_smoke20_cal_fit.json`'s archive (same SHA-256); otherwise report the largest difference and judge it against the S4 smoke limit (mean KL ≤ 0.01) |
| Colab A100: adapted BF16 eager on the first 100 `cal_fit` tiles | Rule-1 timing (≥ 20 warm-up, ≥ 200 timed); parity against the RTX 3090 eager `cal_fit` logits on the same 100 tiles with top-1 flips ≤ 2% (the S2 engine-drift limit); ≤ 5 compute units; VM stopped and `Active assignments: 0` verified. If it cannot run inside the cap, the A100 row is reported as missing |

## 3. Release audit

- Every dataset, model and code licence in `benchmarks/PROVENANCE.md` and the copied-code headers
  checked against its source; the result recorded per entry.
- Scan of the working tree **and git history** for: personal e-mail addresses, home-directory
  paths, host names, private workspace references, client or employer names, credentials and
  tokens. Every finding is listed with its location and a fix. Fixes inside the working tree are
  committed. History rewrites, author identity and publication wait for the owner.
- Fresh-clone install and quality gates as in section 2.

## Decision log

- 2026-12-02 decision: rows, columns, pass rules and the audit list above were fixed before any S5 output. The A100 row is limited to speed and agreement on `cal_fit` because a `val_eval` read is outside S5. (window brief `window-2026-12-02`)
