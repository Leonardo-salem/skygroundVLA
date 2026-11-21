#!/usr/bin/env bash
# D6 DAgger round 2 (#128): round 1 raised val success from 67.5% to 95.0% (rule 2), so the round-1 model flew 200
# new training episodes and the expert labelled every state it visited (data/d6/dagger/r2, scripts/d6_record.py
# --adapter runs/d6_dagger1/last --seed 2 --per-task 50); training continues from the round-1 adapter for one epoch
# over the demonstrations plus rounds 1 and 2, evaluated on the whole dev split every 800 steps. Smoke first:
#   scripts/smoke.sh d6_dagger2 --dataset d6dagger2 --answer action --sensors rgb tir --eval-splits dev \
#       --init-adapter runs/d6_dagger1/last
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/d6_dagger2
ln -sfn ../data/runs/d6_dagger2 runs/d6_dagger2
.venv/bin/python -m skyground_vla.train --out runs/d6_dagger2 --dataset d6dagger2 --answer action \
    --sensors rgb tir --eval-splits dev --init-adapter runs/d6_dagger1/last --epochs 1 --eval-every 800 --resume "$@" \
    >> runs/d6_dagger2/train.log 2>&1
