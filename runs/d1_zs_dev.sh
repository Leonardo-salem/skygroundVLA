#!/usr/bin/env bash
# D1 zero-shot Qwen3.5-4B on the RefDrone dev split by video sequence (#14, #22): the no-match baseline that val
# cannot give. Same settings as the zero-shot val run at 1 MP (#12).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=runs/d1_zs_dev/dev_px1000000
[ -f $out/metrics.json ] && exit 0
mkdir -p $out
.venv/bin/python -m skyground_vla.eval --split dev --max-pixels 1000000 --batch-size 32 --out $out > $out/eval.log 2>&1
