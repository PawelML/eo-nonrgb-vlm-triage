# Data and model provenance

Every external input of the benchmark, with its exact version and licence, recorded before it was
downloaded or used. Raw rasters, tiles and weights stay out of git (`benchmarks/data/` and the
workstation's `/data/...` folders); the deterministic builder and the SHA-256 lockfile are committed.

## Dataset: MMFlood (primary, Gate S0)

| Field | Value |
| --- | --- |
| Name | MMFlood: A Multimodal Dataset for Flood Delineation from Satellite Imagery (v1.0.0) |
| Authors | Montello, Arnaudo, Rossi (IEEE Access, 2022) |
| Source | Zenodo record [6534637](https://zenodo.org/records/6534637), file `mmflood.zip` |
| Size / checksum | 11,256,598,941 bytes, MD5 `2817eb94107f1c96ef68d843010bdf97` (published on the record and checked by the builder) |
| Licence | **CC-BY-4.0** (declared on the Zenodo record) |
| Access | Anonymous HTTPS download, no login, no CAPTCHA |
| Layers used | `s1_raw` — Sentinel-1 IW GRD, VV and VH, float32 linear backscatter, 20 m (Copernicus Sentinel data, free and open under the Copernicus licence); `mask` — flood extent rasterised from manually validated Copernicus EMS rapid-mapping delineations |
| Layers **not** used | `hydro` (OpenStreetMap hydrography, ODbL — share-alike, outside this repository's licence policy) and `DEM` are never extracted or read |
| Event metadata | `activations.json`: EMS activation code, country, dates |

Attribution: contains modified Copernicus Sentinel data (2014–2021) and Copernicus Emergency
Management Service information; MMFlood © its authors, CC-BY-4.0.

Rejected candidate: **Sen1Floods11** (`gs://sen1floods11`, v1.1). Its STAC catalog declares
`"license": "proprietary"` for the hand-labelled source and label collections and its GitHub
repository has no licence file, so a permissive licence could not be verified from the canonical
source.

The frozen benchmark derived from MMFlood is `benchmarks/frozen/eo-triage-v1.lock.json`, built by
`benchmarks/scripts/build_dataset.py`.

## Model: basal-omni-1.0-mini (zero-shot VLM row, adaptation target)

| Field | Value |
| --- | --- |
| Checkpoint | [`Remek/basal-omni-1.0-mini`](https://huggingface.co/Remek/basal-omni-1.0-mini) at revision `7aa563b413674ddf2418ff85395aff74a12128d3` |
| Weights | `model.safetensors`, SHA-256 `dd79e50cad8858c1593efab8b301a538059d68e3b70dd8768ade2f790ae6ac9b`; checksum manifest `SHA256SUMS` SHA-256 `8120abfe2624d9399dfed691ea556ed94fba6ece4f19f4d2122a433e6d94bc61` |
| Licence | Apache-2.0 (model card); the snapshot ships no standalone LICENSE file |
| Base model | `google/gemma-4-E4B-it` at `ee0ef6023621cff504d758262d4e04895a5af4a2` (Apache-2.0 per its revision metadata) |
| Engine | [`basal`](https://github.com/rkinas/basal) 2.8.1 at commit `50ce7997520b336e214d6f916aa3e0e4ed83cdc7`, Apache-2.0 |
| Local copy | The snapshot verified by the sibling project `basal-omni-inference-opt` (same author); every file is re-checked against `SHA256SUMS` before a scored run |

## Non-VLM baselines

- ResNet-18 architecture from `torchvision` 0.26 (BSD-3-Clause), **randomly initialised** and
  trained only on `train_adapt`; no pretrained weights are downloaded.
- Spectral logistic regression on fixed dB statistics, NumPy only, trained only on `train_adapt`.

## Runtimes and tooling (Gates S2–S4)

Each licence below was checked on its canonical page on 2026-12-02 (S5 release audit). None of
these projects is vendored here beyond the files named in their source headers.

| Component | Version used | Licence (as declared at the source) | Used for |
| --- | --- | --- | --- |
| [vLLM](https://github.com/vllm-project/vllm) | 0.31.0 | Apache-2.0 | S2 serving of the BF16, W4A16 and FP8 rows |
| [llm-compressor](https://github.com/vllm-project/llm-compressor) | 0.15.0 | Apache-2.0 | S2 GPTQ W4A16 build |
| [compressed-tensors](https://pypi.org/project/compressed-tensors/) | 0.20.1 | Apache-2.0 | W4A16 checkpoint format, S4 lossless repack |
| [TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM) | 0.10.0, git `71dd1bae` | Apache-2.0 | S4 Jetson runtime; four patches in `patches/`, copied from `basal-omni-inference-opt` |
| [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (`nvidia-modelopt`) | 0.45.0 | Apache-2.0 | S4 ONNX export environment |
| [nlohmann/json](https://github.com/nlohmann/json) | submodule `722c0349` of TensorRT-Edge-LLM | MIT | header used to compile `benchmarks/jetson/encode_prompts.cpp` on the board (not copied) |

The Gemma 4 base licence link on the model card resolves to the plain Apache License 2.0 text
(`gemma.ai/resources/apache-2/`). NVIDIA's CUDA, cuDNN and TensorRT libraries (workstation, Colab,
JetPack 6.2 on the board) are vendor prerequisites under NVIDIA's own licences; they are neither
distributed nor downloaded by this repository's scripts.

Code copied from the sibling project `basal-omni-inference-opt` (same author, Apache-2.0, commit
`e292235`) carries a header naming the source file in every copied file.
