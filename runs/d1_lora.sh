#!/usr/bin/env bash
# D1 first LoRA run on RefDrone (#13): thermoground's recipe with plain multi-box answers, 1 MP cap (#12), 2 epochs
# (1,460 steps). Evals at 400 / 800 / 1,200 on fixed 400-expression subsets of val and dev (a looping answer holds
# its batch for 1,024 tokens); the last step is scored on the full splits with eval.py and the merged adapter.
# Rules in docs/notebook.md, 2026-10-17 21:06.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/d1_lora
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m skyground_vla.train --out runs/d1_lora --max-pixels 1000000 \
    --batch-size 2 --grad-accum 8 --eval-every 400 --eval-limit 400 --eval-batch-size 64 --resume \
    >> runs/d1_lora/train.log 2>&1
for split in val dev; do
    [ -f runs/d1_lora/final_$split/metrics.json ] && continue
    mkdir -p runs/d1_lora/final_$split
    .venv/bin/python -m skyground_vla.eval --adapter runs/d1_lora/step-1460 --answer plain --split $split \
        --max-pixels 1000000 --batch-size 64 --out runs/d1_lora/final_$split > runs/d1_lora/final_$split/eval.log 2>&1
done
