#!/usr/bin/env bash
# D3 lock probe (#74): can the D2 models find M3OT's vehicles (100-120 m, ~13 px) from one frame? Eval only, plain
# answers for the D2 adapters, JSON for the base model. Rule (set before the runs): D3 keeps the D2 RGB + thermal model
# if its val Acc_img is at least 80, otherwise an M3OT LoRA is trained. Train scenes too (never trained on): all lights.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/d3_lock_probe
ln -sfn ../data/runs/d3_lock_probe runs/d3_lock_probe
ev() {
    name=$1
    shift
    [ -f runs/d3_lock_probe/$name/metrics.json ] && return
    mkdir -p runs/d3_lock_probe/$name
    .venv/bin/python -m skyground_vla.eval --dataset m3ot --batch-size 32 --out runs/d3_lock_probe/$name "$@" \
        > runs/d3_lock_probe/$name/eval.log 2>&1
}
rgbt="--adapter runs/d2_lora_rgbt/step-4206 --answer plain --sensors rgb tir"
rgb="--adapter runs/d2_lora_rgb/step-4206 --answer plain --sensors rgb"
ev val_d2_rgbt --split val $rgbt
ev val_d2_rgb --split val $rgb
ev val_zs_rgb --split val --sensors rgb
ev train_d2_rgbt --split train $rgbt
ev train_d2_rgb --split train $rgb
