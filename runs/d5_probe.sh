#!/usr/bin/env bash
# D5 grounding probe (#110): which model finds AirSimNH's cars from D5's sentences. The D3 model (RGB + synthetic
# thermal), the D1 final model (RGB, RefDrone; it reads images upscaled 2x), and the base model zero-shot, each on the
# 200 probe frames (data/sim/d5_probe/val). Scored as single-shot locks (#77) by scripts/d5_probe_score.py.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/d5_probe
ln -sfn ../data/runs/d5_probe runs/d5_probe
ev() {
    name=$1
    shift
    out=runs/d5_probe/$name
    [ -f $out/metrics.json ] && return
    mkdir -p $out
    .venv/bin/python -m skyground_vla.eval --dataset d5probe --split val --out $out "$@" > $out/eval.log 2>&1
}
ev d3_rgbt --adapter runs/d3_lora_rgbt/step-106 --answer plain --sensors rgb tir --batch-size 32
ev d1_rgb --adapter runs/d1_lora_2x/step-600 --answer plain --scale 2 --max-pixels 6000000 --batch-size 16
ev zs_rgb --answer json --batch-size 16
.venv/bin/python scripts/d5_probe_score.py runs/d5_probe/d3_rgbt runs/d5_probe/d1_rgb runs/d5_probe/zs_rgb \
    > runs/d5_probe/score.txt
