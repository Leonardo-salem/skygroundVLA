#!/usr/bin/env bash
# D6 DAgger round 1 (#128): the SFT model (#127) flew 200 new training episodes and the expert labelled every state
# it visited (data/d6/dagger/r1, scripts/d6_record.py --adapter runs/d6_sft/last --seed 1 --per-task 50); training
# continues from the SFT adapter for one epoch over the demonstrations plus round 1, evaluated on the whole dev
# split every 800 steps (one evaluation takes about 12 min). Smoke first:
#   scripts/smoke.sh d6_dagger1 --dataset d6dagger --answer action --sensors rgb tir --eval-splits dev \
#       --init-adapter runs/d6_sft/last
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/d6_dagger1
ln -sfn ../data/runs/d6_dagger1 runs/d6_dagger1
.venv/bin/python -m skyground_vla.train --out runs/d6_dagger1 --dataset d6dagger --answer action \
    --sensors rgb tir --eval-splits dev --init-adapter runs/d6_sft/last --epochs 1 --eval-every 800 --resume "$@" \
    >> runs/d6_dagger1/train.log 2>&1
