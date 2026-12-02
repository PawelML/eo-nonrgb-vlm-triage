#!/bin/bash
# S2 phase 2 on a Colab L4 VM (platform colab_l4_sm89). Uploaded beside this script in /content:
#   eo.tar.gz          this repository at a clean commit, with .git (so runs record git_commit)
#   eval_tiles.tar.gz  eo-triage-v1 cal_fit + val_eval records and their linear tiles
#   s1_adapter.tar.gz  the S1 adapter (best_adapter, run.json) and S1 eager cal_fit logits
# Steps: environments as on the workstation (uv.lock main env; vLLM 0.31.0 env), the pinned public
# base model from Hugging Face, the merged S1 model rebuilt and compared file by file, then rows
# l4_eager_bf16, l4_vllm_bf16 and l4_vllm_fp8, each written to /content/out, then the fused-prep check and
# timing of both vLLM rows. Outputs never go into
# the repository copy, so every run records a clean commit. Ends by writing /content/DONE.
set -euxo pipefail
cd /content
trap 'tar czf /content/out.tar.gz -C /content out; touch /content/FAILED' ERR
export HF_HOME=/content/hf UV_LINK_MODE=copy
pip install -q uv
mkdir -p data out models
tar xzf eo.tar.gz
tar xzf eval_tiles.tar.gz -C data
tar xzf s1_adapter.tar.gz -C data
nvidia-smi > out/nvidia-smi.txt
python3 --version > out/colab_python.txt
python3 -c "import torch; print(torch.__version__, torch.version.cuda)" >> out/colab_python.txt || true

cd /content/eo-nonrgb-vlm-triage
# the archive keeps the workstation's file owner; the VM runs as root
git config --global --add safe.directory /content/eo-nonrgb-vlm-triage
git status --porcelain | tee /content/out/git_status.txt
test -z "$(git status --porcelain)"
uv sync --extra server --frozen
uv venv --python 3.12 /content/venv-vllm
uv pip install --python /content/venv-vllm/bin/python --torch-backend=cu130 \
  'vllm==0.31.0' 'pillow==12.3.0' \
  'basal[media] @ git+https://github.com/rkinas/basal.git@50ce7997520b336e214d6f916aa3e0e4ed83cdc7'
uv pip install --python /content/venv-vllm/bin/python --no-deps -e .
PY=.venv/bin/python
V=/content/venv-vllm/bin/python

$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Remek/basal-omni-1.0-mini', revision='7aa563b413674ddf2418ff85395aff74a12128d3', local_dir='/content/models/base')"
$PY benchmarks/scripts/rebuild_merged.py --model /content/models/base \
  --adapter /content/data/s1/runs/f1/best_adapter --run-json /content/data/s1/runs/f1/run.json \
  --out /content/models/merged --platform colab_l4_sm89 --report /content/out/merged_rebuild.json
rm -rf /content/models/base

R=/content/data/eo-triage-v1
$PY benchmarks/scripts/run_vlm_zero_shot.py --model /content/models/merged --root $R \
  --adapted-from /content/out/merged_rebuild.json --platform colab_l4_sm89 --row l4_eager_bf16 \
  --out-dir /content/out/l4_eager_bf16 > /content/out/l4_eager_bf16.log 2>&1

C="--checkpoint /content/models/merged --provenance /content/out/merged_rebuild.json --root $R --platform colab_l4_sm89 --artifacts-dir /content/out/artifacts"
$V benchmarks/scripts/run_vllm.py --row l4_vllm_bf16 $C --out-dir /content/out/l4_vllm_bf16 \
  --check --reference /content/data/s1/vlm/cal_fit_logits.npz > /content/out/l4_vllm_bf16_check.log 2>&1
$V benchmarks/scripts/run_vllm.py --row l4_vllm_bf16 $C --out-dir /content/out/l4_vllm_bf16 \
  --logits > /content/out/l4_vllm_bf16_logits.log 2>&1
$V benchmarks/scripts/run_vllm.py --row l4_vllm_bf16 $C --out-dir /content/out/l4_vllm_bf16 \
  --time > /content/out/l4_vllm_bf16_time.log 2>&1

F="--row l4_vllm_fp8 $C --vllm-quantization fp8 --out-dir /content/out/l4_vllm_fp8"
$V benchmarks/scripts/run_vllm.py $F --check \
  --reference /content/out/l4_vllm_bf16/check_logits.npz > /content/out/l4_vllm_fp8_check.log 2>&1
$V benchmarks/scripts/run_vllm.py $F --logits > /content/out/l4_vllm_fp8_logits.log 2>&1
$V benchmarks/scripts/run_vllm.py $F --time > /content/out/l4_vllm_fp8_time.log 2>&1

# Fused GPU tile prep (phase 3 kernels) on SM 8.9: check against each row's reference-prep check
# logits (expected identical), then Rule-1 timing.
for row in l4_vllm_bf16 l4_vllm_fp8; do
  Q=""; [ $row = l4_vllm_fp8 ] && Q="--vllm-quantization fp8"
  $V benchmarks/scripts/run_vllm.py --row ${row}_fused --prep fused $C $Q \
    --out-dir /content/out/${row}_fused --check \
    --reference /content/out/$row/check_logits.npz > /content/out/${row}_fused_check.log 2>&1
  $V benchmarks/scripts/run_vllm.py --row ${row}_fused --prep fused $C $Q \
    --out-dir /content/out/${row}_fused --time > /content/out/${row}_fused_time.log 2>&1
done

tar czf /content/out.tar.gz -C /content out
touch /content/DONE
