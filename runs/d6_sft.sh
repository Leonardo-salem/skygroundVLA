#!/usr/bin/env bash
# D6 SFT (#127): Qwen3.5-4B + LoRA on the expert pilot (#125), one action word per step from RGB + synthetic thermal
# and the action question; thermoground's recipe, 2 epochs; teacher-forced dev accuracy every 400 steps. Rule 1:
# stop at step 800 if dev accuracy is not above always naming the most common word. Smoke first:
#   scripts/smoke.sh d6_sft --dataset d6expert --answer action --sensors rgb tir --eval-splits dev
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/d6_sft
ln -sfn ../data/runs/d6_sft runs/d6_sft
.venv/bin/python -m skyground_vla.train --out runs/d6_sft --dataset d6expert --answer action \
    --sensors rgb tir --eval-splits dev --resume "$@" >> runs/d6_sft/train.log 2>&1
