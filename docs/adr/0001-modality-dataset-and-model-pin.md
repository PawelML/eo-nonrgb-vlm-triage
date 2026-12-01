# ADR-0001 — Modality, dataset, taxonomy, model and baseline pin

**Status:** Accepted for Gate S0 (2026-12-01). Every choice below was fixed before any model output
on `cal_fit` or `val_eval` was read.

## 1. Modality and dataset: Sentinel-1 SAR flood triage on MMFlood

- **Modality:** Sentinel-1 C-band SAR (IW GRD, VV + VH, 20 m). Radar backscatter has no RGB
  counterpart: water is dark because the surface is smooth, not because of its colour, and speckle
  noise is everywhere. This is the regime where RGB-pretrained VLMs are expected to fail.
- **Dataset:** MMFlood v1.0.0 (Zenodo 6534637, CC-BY-4.0, anonymous scripted download, published
  MD5 checked). 1,748 SAR images of 95 Copernicus EMS flood activations in 42 countries with
  manually validated flood masks. Details and attribution: [`benchmarks/PROVENANCE.md`](../../benchmarks/PROVENANCE.md).
- **Rejected:** Sen1Floods11 (licence declared `proprietary` in its own STAC catalog, no licence
  file), Sen2Fire (CC-BY-4.0, but only four scenes from one region, too few groups for a
  geography-disjoint three-way split), S1S2-Water (165 GB), Kuro Siwo (no verified record found).
- **Layers:** only `s1_raw` and `mask`. MMFlood's `hydro` layer is OpenStreetMap data (ODbL,
  share-alike), outside this repository's licence policy, and is never extracted. Consequence: no
  permanent-water ground truth exists in the benchmark.

## 2. Tiles, taxonomy and labelling rule

- 256 × 256 px tiles (5.12 km × 5.12 km), non-overlapping, cut from every image.
- A tile enters the benchmark only if at least 90% of its pixels have valid VV and VH.
- Flood fraction `f` = flooded valid pixels / valid pixels (EMS mask value 1):

| Class (option order) | Rule | Triage action when confident |
| --- | --- | --- |
| `no_flood` | `f < 0.5%` | `discard_nominal_or_cloud` |
| `minor_flood` (hazard) | `2% <= f < 20%` | `compact_hazard_alert` |
| `major_flood` (hazard) | `f >= 20%` | `compact_hazard_alert` |
| (left out) | `0.5% <= f < 2%` | ambiguous band, counted in the lockfile |

Any tile whose top calibrated confidence is below `tau` is escalated to `uncertain_downlink_raw`.

**Known label limitation:** EMS masks delineate the observed flood inside the mapped area of
interest; flooded pixels outside it, or water EMS classed as normal water, count as `no_flood`. A
single SAR acquisition cannot tell flood water from a river or lake, so some `no_flood` tiles
contain permanent water that looks like flooding. Both models face the same labels.

## 3. Downlink byte model

Fixed before scoring: `discard` = 64 B, `compact_hazard_alert` = 4,096 B, `uncertain_downlink_raw` =
the raw tile, 256 × 256 px × 2 bands × 2 bytes = **262,144 B** (16-bit samples, as Sentinel-1 GRD
digital numbers; the same for every tile).

## 4. Splits (geography-disjoint)

- Group key: **country** (from `activations.json`), stronger than event-level grouping: no event,
  scene, river basin or repeat acquisition can appear in two splits.
- Countries are taken in salted SHA-256 order (salt `eo-triage-v1`): `val_eval` until it holds 20%
  of the candidate tiles, then `cal_fit` until 15%, the rest `train_adapt`.
- At most 24 tiles per image and at most 8,000 / 1,000 / 1,500 tiles for `train_adapt` / `cal_fit`
  / `val_eval`, both chosen in salted-hash order (uniform; the natural class mix is kept).
- Locked in `benchmarks/frozen/eo-triage-v1.lock.json` (every sample ID, tile SHA-256, country,
  event and label) and enforced by `tests/test_split_integrity.py`.

## 5. Radiometric preprocessing contract

Linear σ⁰ → dB (`10 log10`). The VLM receives an 8-bit false-colour PNG with fixed physical
ranges: red = VV dB in [−25, 0], green = VH dB in [−32, −5], blue = VV − VH dB in [0, 15]; invalid
pixels black. No per-tile or per-scene stretch, so the same physical backscatter always gives
the same pixel value. The non-VLM baseline receives the two dB bands, centred by fixed constants
(−12, −19 dB) and divided by 6. Code: `src/eo_triage/data/sar.py`.

## 6. VLM backbone: basal-omni-1.0-mini (Gemma 4 E4B), single-pass

- `Remek/basal-omni-1.0-mini` at `7aa563b4…`, Apache-2.0, run with the pinned `basal` 2.8.1 engine
  (commit `50ce7997…`), eager BF16, media on, one option order. One forward per tile; the option
  logits are read at the answer position (no decoding, no JSON parsing).
- The fixed zero-shot prompt is `triage-prompt-v1` in `src/eo_triage/vlm/prompt.py`.
- Why this model rather than a Qwen-VL fallback: the single-pass typed-decision readout is the
  model's native contract, its RTX 3090 / Jetson behaviour is already measured in the sibling
  project `basal-omni-inference-opt` (eager, W4A16 on vLLM, TensorRT-Edge-LLM INT4 on the Orin NX,
  ~11 GB footprint accepted there), and the S0 LoRA smoke check (section 8) found no blocker.
- The upstream `basal-finetune` tool is text-only, so S1 needs its own image-aware LoRA loop. The
  S0 smoke check shows that loop works.

## 7. Non-VLM baselines

- **Pinned:** ResNet-18 (torchvision architecture, randomly initialised, 2-channel stem), trained on
  `train_adapt` only; epoch selected on an internal holdout of whole `train_adapt` countries.
- **Second sanity row:** multinomial logistic regression on 11 fixed dB statistics (dark-pixel
  fractions at fixed thresholds, band means and standard deviations, mean cross-polarisation
  ratio), trained on `train_adapt` only.

## 8. Evidence

Filled in from `artifacts/s0/` after the runs; see the Gate S0 README there.
