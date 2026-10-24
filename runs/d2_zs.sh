#!/usr/bin/env bash
# D2 zero-shot baselines on DVRef val (#38): Qwen3.5-4B, JSON answers, RGB only vs RGB + thermal (two images, boxes on
# the RGB image). Scored overall and per illumination group; compared per group with paired McNemar.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ev() {
    name=$1
    shift
    [ -f runs/d2_zs/$name/metrics.json ] && return
    mkdir -p runs/d2_zs/$name
    .venv/bin/python -m skyground_vla.eval --dataset dvref --split val --batch-size 32 --out runs/d2_zs/$name "$@" \
        > runs/d2_zs/$name/eval.log 2>&1
}
ev val_rgb --sensors rgb
ev val_rgbt --sensors rgb tir
