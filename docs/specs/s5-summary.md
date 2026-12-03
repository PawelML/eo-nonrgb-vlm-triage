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
| Recalibrated triage of adapted BF16 and vLLM W4A16 (both policies) | `rtx3090_server` | S3 |
| Raw-score triage of adapted BF16 and vLLM W4A16 using the S4 fit (both policies) | `rtx3090_server` | S4 |
| Jetson W4A16 (TensorRT-Edge-LLM) | `jetson_edge_verified` | S4 |
| Adapted BF16, eager (speed and peak VRAM only) | `colab_a100_sm80` | S5 spot check |

**Columns** (blank, not estimated, when the source has none): `val_eval` Macro-F1 and its 95% CI;
hazard recall; uniform ECE; downlink saved and missed floods under the S0 policy and the
two-threshold policy (S3/S4 triage rows); p50 / p95 latency and tiles/s at batch 1; peak GPU
memory (server, Colab) or board RAM used (Jetson); joules per tile (Jetson only). The appendix
reports Colab compute units once per gate, with a reason where JSON evidence is absent.

A row measured on one platform and scored on another records both (`platform`,
`scores_platform`). The A100 row has no `val_eval` metrics because a second read is outside S5.
Report the `cal_fit` reproducibility checks from committed `artifacts/s5/rtx3090_spot.json` and
`artifacts/s5/a100_spot.json`, with one row per available record. Include speed, memory, parity
against the S1 RTX 3090 reference, and the recorded parity check result.

**Figures:** Macro-F1 vs. p50 latency per platform; downlink saved vs. missed floods for the
triage rows under both policies; one bar chart of latency and energy for the Jetson.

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
- 2026-12-02 decision: display the event-cluster confidence intervals and the frozen 5% operating points. For S0–S2 use the recorded empirical point with its threshold from `cal_fit`. For S3 use the recalibrated variant, and for S4 use the pre-declared raw variant with both policies and the Clopper–Pearson primary point. (these match the gates' headline comparisons)
- 2026-12-02 decision: leave S3 timing and memory blank. (S3 scored saved logits and did not benchmark the calibrated triage pipeline)
- 2026-12-02 decision: use the Jetson batch-1 latency record for main-table speed and energy and its run in the memory summary for peak board RAM. (batch-4 and paced-soak measurements have separate timing scopes)
- 2026-12-02 finding: the initial summary has no committed Jetson benchmark, memory or soak records and no A100 spot check. The existing Colab spend disclosures are in prose. (those numeric cells stay blank until there is JSON evidence)
- 2026-12-02 decision: use the spot producer's `timing`, `parity` and `checks` fields from `rtx3090_spot.json` and optional `a100_spot.json`. (the rebased producer and committed RTX 3090 record establish the schema)
- 2026-12-02 decision: add the two raw-score S4 server reference rows just above Jetson, omit the unrecorded classifier missed-hazard column, and show Colab spend once per gate in the appendix. (S4 server and board rows now share the score variant and fit, and the spend applies to whole gates)
- 2026-12-02 finding: Colab A100 spot check (`colab_a100_sm80`, NVIDIA A100-SXM4-40GB, driver 580.82.07, torch 2.11.0+cu128; repository commit 85b2759 on the VM, clean). The merged model rebuilt on the VM from the public base and the S1 adapter is file-identical to the local snapshot (9 of 9 files). On the first 100 `cal_fit` tiles: 1 top-1 flip against the RTX 3090 S1 logits (limit 2%, passed), mean KL 8.1e-5; Rule-1 eager latency p50 223.6 ms (RTX 3090, same script and tiles: 195.6 ms; that rerun reproduced the S1 logits bit for bit). Spend 1.38 compute units (balance 195.14 → 193.76; cap 5): one session 22:32–22:42, stopped with `colab stop`, `Active assignments: 0` verified. The first assignment attempt (22:26) failed with "Service Unavailable" and billed nothing. Inputs went over `colab ssh --proxy-mode` with rsync (199 MB in 90 s) instead of the S2 chunked uploads.
- 2026-12-02 finding: fresh clone on the workstation (99d4896, separate venv): with a bare `uv sync`, ruff passes but mypy (18 errors: no torch, no matplotlib) and pytest (collection error: no torch) fail; with `uv sync --extra server --extra plots`, every check passes (250 passed, 1 skipped, 5 deselected). Fix: the quality-gate commands in `AGENTS.md` and `CLAUDE.md` now start with that sync. (the checks always ran in the project venv, which has both extras)
- 2026-12-02 finding: release-audit scan (term list and scanner kept outside this repository) of the tree at 97177ca, all 87 commits, messages and identities; rerun at the final S5 head before hand-back: no employer, contract, financial, client, credential or token term. Findings for the owner: (1) every commit's author/committer address is built from the workstation host name and private network name; (2) the user name appears in 3 committed board records (`option_logprobs.path` of `jetson_smoke20_cal_fit.json`, `jetson_cal_fit.json`, `jetson_val_eval.json`) — the runner now records that path home-relative (e4fa626), committed evidence is left as recorded; (3) every recorded reproduction command contains the name of the parent workspace folder (`~/CODE/<workspace>/eo-nonrgb-vlm-triage/...`). History rewrites and author identity wait for the owner.
- 2026-12-02 finding: licences checked at their sources (MMFlood CC-BY-4.0 on Zenodo; basal-omni-1.0-mini and Gemma 4 E4B Apache-2.0, the Gemma licence link resolving to the plain Apache 2.0 text; basal, vLLM, llm-compressor, TensorRT-Edge-LLM, nvidia-modelopt, compressed-tensors Apache-2.0; nlohmann/json MIT). `benchmarks/PROVENANCE.md` gained the S2–S4 runtimes (e878bec); the copied TensorRT-Edge-LLM patches gained a README naming their origin (99d4896); every copied Python file already names its source file and commit.
- 2026-12-02 finding: board spot check passed. A fresh clone (from a git bundle of `main` at 39f356a) on the Jetson ran `run_jetson.py --split cal_fit --limit 20` with the S4 engines (`jetson_edge_verified`, 40W, 23:27): the option log-probability archive is byte-identical to the S4 smoke archive (SHA-256 dff4e7a2…, both). Record `artifacts/s5/jetson_fresh_smoke20_cal_fit.json`. The first attempt failed at import because my wrapper omitted `PYTHONPATH=src` (documented in `benchmarks/jetson/README.md`); nothing ran, and the clone was removed and redone.
- 2026-12-02 decision: the summary also reports the board fresh-clone check (archive SHA-256 of the rerun vs the S4 smoke archive) and the three soak threshold verdicts from `artifacts/s4/jetson_soak_analysis.json`, each with its source. (both are S4/S5 evidence a reader needs beside the speed rows)
- 2026-12-02 finding: summary regenerated at 8c8e762 (`artifacts/summary/`, commit 3270e7d) from committed evidence only; every row is filled where a source exists. Colab compute units stay blank for every gate: no gate records its spend in JSON (S2: 4.86, S5: 1.38, both in decision logs), so the appendix states the reason instead of a number. This is weaker than the plan's "Colab CCU cost" column and is reported as such.
- 2026-12-02 finding: privacy scan rerun at b36dfb1 (102 commits). New since the first scan: the user name appears in three more board records written by `bench_jetson.py` (`jetson_bench_b1.json`, `jetson_bench_b4.json`, `jetson_soak.json`: the tegrastats log path and the user column of the recorded process list). Fixed for future runs (the process list drops the user column, the log path is home-relative and the readers expand it); the committed records stay as recorded. The financial-number pattern matches only hashes, timestamps and test constants (false positives); the "private workspace" pattern matches this repository's own rule text in `AGENTS.md` and this spec. Nothing else changed.
- 2026-12-03 decision: owner chose the release options: author and committer of all 103 commits rewritten to the GitHub no-reply address before the first push (old history kept as a bundle outside the repository); the user name in board records and the workspace folder name in recorded commands are left as recorded. Trees, dates, names and messages are unchanged (checked commit by commit); `docs/provenance/commit-map.tsv` maps old to new IDs and `tests/test_commit_provenance.py` (copied from basal-omni-inference-opt) checks that every recorded commit resolves. (Same procedure as the sibling; evidence files keep their checksums.)
- 2026-12-03 finding: the new provenance test found one record made from a dirty tree: `artifacts/s4/frozen_two_threshold.json` (`fd025a8…-dirty`). The only uncommitted file was its input `artifacts/s4/frozen_fit.json`, written by the preceding fit step at the same commit; both were committed together in 27c3b66, with no code change in between. Left as recorded; the test lists it by name, so a new dirty record fails. (Harmless, but the record does not say so itself.)
