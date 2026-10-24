#!/usr/bin/env bash
# D2 LoRA on DVRef train (#40), input: rgb tir. #13's recipe, effective batch 16 as 4 x 4, 2 epochs (4,208 steps); evals every
# 400 steps on a fixed 400-expression val subset, the last step on the full val per illumination group. Rules in #40.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/d2_lora_rgbt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m skyground_vla.train --out runs/d2_lora_rgbt --dataset dvref --eval-splits val --sensors rgb tir \
    --batch-size 4 --grad-accum 4 --eval-every 400 --eval-limit 400 --eval-batch-size 32 --resume \
    >> runs/d2_lora_rgbt/train.log 2>&1
last=$(ls -d runs/d2_lora_rgbt/step-* | sort -t- -k2 -n | tail -1)
[ -f runs/d2_lora_rgbt/final_val/metrics.json ] && exit 0
mkdir -p runs/d2_lora_rgbt/final_val
.venv/bin/python -m skyground_vla.eval --dataset dvref --split val --sensors rgb tir --adapter $last --answer plain \
    --batch-size 32 --out runs/d2_lora_rgbt/final_val > runs/d2_lora_rgbt/final_val/eval.log 2>&1
