<!-- Copied from basal-omni-inference-opt benchmarks/jetson/README.md (commit e292235), Apache-2.0; adapted for eo-nonrgb-vlm-triage Gate S4. -->
# Jetson-side helpers (S4)

`encode_prompts.cpp` encodes prompts with TensorRT-Edge-LLM's own tokenizer, so the board can
check that the runtime tokenizes every frozen prompt exactly like the reference processor
(`benchmarks/scripts/check_jetson_tokens.py`). It links only the tokenizer's objects from the
runtime's core library (the CUDA objects in that library need a device link step this tool does
not need). `~/eo-s4` holds the patched runtime source (`trt-edgellm-0.10.0`, no build), a
checkout of this repository as `repo/`, and everything else the gate creates. The runtime
binaries are an existing user-space build of the identical patched source (see the S4 spec
decision log), used read-only through `B`; the header-only JSON library comes from that
checkout's submodule at the commit our source pins (722c0349). Build on the board, from `~/eo-s4`:

```bash
R=trt-edgellm-0.10.0
B=$HOME/basal-b4/trt-edgellm-0.10.0/build   # read-only runtime build
mkdir -p tokobj && (cd tokobj && ar x $B/cpp/libedgellmCore.a \
  stringUtils.cpp.o utf8.cpp.o preTokenizer.cpp.o tokenEncoder.cpp.o tokenizer.cpp.o \
  tokenizerUtils.cpp.o unicodeData.cpp.o)
g++ -std=c++17 -O2 -I$R/cpp -I$B/../3rdParty/nlohmannJson/include -I/usr/local/cuda/include \
  repo/benchmarks/jetson/encode_prompts.cpp tokobj/*.o -o encode_prompts \
  -L/usr/local/cuda/lib64 -lcudart -lnvinfer
```

Board-side scripts run from `~/eo-s4/repo` with `PYTHONPATH=src python3 benchmarks/scripts/<x>.py`
and `--runtime $B`.

Rebuild it after every runtime patch that touches the tokenizer.
