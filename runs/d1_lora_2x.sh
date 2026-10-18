#!/usr/bin/env bash
# D1 LoRA run on 2x-upscaled images (#27): #13's recipe, every image upscaled 2x per side (6 MP cap), sequence-based
# dev split (#22). Gradient checkpointing: ~3,700 visual tokens per image. Evals at 400 / 800 / 1,200 on fixed
# 400-expression subsets of val and dev, the last step on the full splits with eval.py. Rules in #27.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/d1_lora_2x
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m skyground_vla.train --out runs/d1_lora_2x --scale 2 --max-pixels 6000000 \
    --batch-size 2 --grad-accum 8 --grad-ckpt --eval-every 400 --eval-limit 400 --eval-batch-size 16 --resume \
    >> runs/d1_lora_2x/train.log 2>&1
last=$(ls -d runs/d1_lora_2x/step-* | sort -t- -k2 -n | tail -1)
for split in val dev; do
    [ -f runs/d1_lora_2x/final_$split/metrics.json ] && continue
    mkdir -p runs/d1_lora_2x/final_$split
    .venv/bin/python -m skyground_vla.eval --adapter $last --answer plain --split $split --scale 2 \
        --max-pixels 6000000 --batch-size 16 --out runs/d1_lora_2x/final_$split > runs/d1_lora_2x/final_$split/eval.log 2>&1
done
