#!/usr/bin/env bash
# D1 resolution probe (#15): zero-shot and the #13 final adapter on the 400-expression val subset of the in-run
# evals, with every image upscaled 2x per side (6 MP cap). The 1 MP side comes from runs/d1_lora/final_val and
# runs/d1_zs_pixels/val_px1000000 restricted to the same expressions. Rule in #15.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ev() {
    name=$1
    shift
    [ -f runs/d1_scale_probe/$name/metrics.json ] && return
    mkdir -p runs/d1_scale_probe/$name
    .venv/bin/python -m skyground_vla.eval --split val --limit 400 --max-pixels 6000000 --scale 2 --batch-size 16 \
        --out runs/d1_scale_probe/$name "$@" > runs/d1_scale_probe/$name/eval.log 2>&1
}
ev ft_2x --adapter runs/d1_lora/step-1460 --answer plain
ev zs_2x
