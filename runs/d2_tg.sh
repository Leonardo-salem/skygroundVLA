#!/usr/bin/env bash
# thermoground's S2 (RGB + thermal, trained on ground-level RGBT-GroundBench) on DVRef val without further training
# (#39): how far phase 1 transfers to the aerial view. Its own prompt and one-box JSON answer.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=runs/d2_tg/val_s2
[ -f $out/metrics.json ] && exit 0
mkdir -p $out
.venv/bin/python -m skyground_vla.eval --dataset dvref --split val --sensors rgb tir --answer thermoground \
    --adapter ~/thermoground/data/backup_adapters/s2_rgbt/step-3324 --batch-size 32 --out $out > $out/eval.log 2>&1
