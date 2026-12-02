# TensorRT-Edge-LLM 0.10.0 patches

Copied from `basal-omni-inference-opt` (same author, Apache-2.0, commit `e292235`,
`patches/trt-edgellm-0.10.0/`), unchanged. They apply to TensorRT-Edge-LLM git
`71dd1bae032e70771265917ec74d3ff4cad07a10` (Apache-2.0) with `git apply`, in numeric order:

| Patch | Purpose |
| --- | --- |
| `0001-logprobs-top-k-256.patch` | return the log-probabilities of up to 256 tokens (the 255 option codes) |
| `0002-bpe-left-neighbour-merge-priority.patch` | BPE merge order matching the reference tokenizer |
| `0003-ple-pad-row-for-multimodal-placeholders.patch` | per-layer-embedding pad row for image placeholder tokens |
| `0004-gemma4-zero-copy-pre-sized-images.patch` | optional zero-copy path for pre-sized images (`EDGELLM_ZERO_COPY_IMAGES=1`) |

Gate S4 used the sibling's board build of the same source with a byte-identical patch diff; see
`docs/specs/s4-jetson.md` (decision log) and `artifacts/s4/jetson_engines.json`.
