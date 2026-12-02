#!/bin/bash
# S5 reproducibility spot check on a Colab A100 VM (platform colab_a100_sm80). Copied to /content
# beside this script before it runs:
#   eo.tar.gz  this repository at a clean commit, with .git (so the record carries git_commit)
#   data/      eo-triage-v1/cal_fit.jsonl and the first 100 cal_fit tiles only (no val_eval file),
#              s1/runs/f1/{best_adapter,run.json} and s1/vlm/cal_fit_logits.npz (RTX 3090 reference)
# Steps: main environment from uv.lock, the pinned public base model from Hugging Face, the merged
# S1 model rebuilt and compared file by file with the hashes recorded in S1, then
# spot_eager_cal_fit.py (logits, Rule-1 timing and parity on the first 100 cal_fit tiles).
# Outputs go to /content/out, outside the repository copy. Ends by writing /content/DONE.
set -euxo pipefail
cd /content
trap 'tar czf /content/out.tar.gz -C /content out; touch /content/FAILED' ERR
export HF_HOME=/content/hf UV_LINK_MODE=copy
mkdir -p out models
pip install -q uv
tar xzf eo.tar.gz
nvidia-smi > out/nvidia-smi.txt
python3 --version > out/colab_python.txt

cd /content/eo-nonrgb-vlm-triage
git config --global --add safe.directory /content/eo-nonrgb-vlm-triage
git status --porcelain | tee /content/out/git_status.txt
test -z "$(git status --porcelain)"
test ! -e /content/data/eo-triage-v1/val_eval.jsonl
uv sync --extra server --frozen
PY=.venv/bin/python

$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Remek/basal-omni-1.0-mini', revision='7aa563b413674ddf2418ff85395aff74a12128d3', local_dir='/content/models/base')"
$PY benchmarks/scripts/rebuild_merged.py --model /content/models/base \
  --adapter /content/data/s1/runs/f1/best_adapter --run-json /content/data/s1/runs/f1/run.json \
  --out /content/models/merged --platform colab_a100_sm80 --report /content/out/merged_rebuild.json
rm -rf /content/models/base

$PY benchmarks/scripts/spot_eager_cal_fit.py --model /content/models/merged \
  --root /content/data/eo-triage-v1 --adapted-from /content/out/merged_rebuild.json \
  --platform colab_a100_sm80 --row a100_eager_bf16_spot \
  --reference /content/data/s1/vlm/cal_fit_logits.npz \
  --out-dir /content/out/a100_spot --artifact /content/out/a100_spot.json \
  > /content/out/a100_spot.log 2>&1

tar czf /content/out.tar.gz -C /content out
touch /content/DONE
