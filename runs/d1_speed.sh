#!/usr/bin/env bash
# Speed of the final D1 model (#16): #27 at step 600 (2x upscaled), batch 1, adapter merged, bf16, 200 val questions;
# next to #13 (1x) for the cost of the upscaling.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sp() {
    out=$1
    shift
    [ -f $out/speed.json ] && return
    mkdir -p $out
    .venv/bin/python -m skyground_vla.speed --answer plain --out $out "$@" > $out/speed.log 2>&1
}
sp runs/d1_speed/final_2x --adapter runs/d1_lora_2x/step-600 --scale 2 --max-pixels 6000000
sp runs/d1_speed/lora_1x --adapter runs/d1_lora/step-1460 --max-pixels 1000000
