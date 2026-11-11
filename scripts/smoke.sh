#!/usr/bin/env bash
# Smoke test before a full run: 64 train samples, 30 steps, eval on 64 samples of each eval split.
# Passes when the loss drops and more than 90% of the answers parse. Usage: scripts/smoke.sh <name> [train.py args]
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?usage: scripts/smoke.sh <name> [train.py args]}
shift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "data/runs/smoke_$name"
ln -sfn "../data/runs/smoke_$name" "runs/smoke_$name"
.venv/bin/python -m skyground_vla.train --out "runs/smoke_$name" \
    --limit 64 --epochs 12 --max-steps 30 --eval-every 30 --eval-limit 64 "$@" > "runs/smoke_$name/train.log" 2>&1
