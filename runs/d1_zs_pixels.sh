#!/usr/bin/env bash
# D1 zero-shot Qwen3.5-4B on RefDrone val at a 1 MP and a 2 MP pixel cap; decides the pixel cap for training
# (rule in docs/notebook.md, 2026-10-17). Same batch size for both, so the speeds compare.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ev() {
    name=$1
    shift
    [ -f runs/d1_zs_pixels/$name/metrics.json ] && return
    mkdir -p runs/d1_zs_pixels/$name
    .venv/bin/python -m skyground_vla.eval --out runs/d1_zs_pixels/$name --batch-size 32 "$@" \
        > runs/d1_zs_pixels/$name/eval.log 2>&1
}
ev val_px1000000 --split val --max-pixels 1000000
ev val_px2000000 --split val --max-pixels 2000000
