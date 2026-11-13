#!/usr/bin/env bash
# D4a pass test (#100): scripted flight over AirSimNH, headless, with the D3 model in the loop, recorded. The D3 model
# with RGB + synthetic thermal, then RGB only on its own flight (same route and seed; frames are captured at slightly
# different moments, so the sentences differ between the two).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/d4_flight
ln -sfn ../data/runs/d4_flight runs/d4_flight
ss -ltn | grep -q ':41451 ' || scripts/airsim.sh AirSimNH
for v in rgbt rgb; do
    sensors=$([ $v = rgb ] && echo "rgb" || echo "rgb tir")
    out=runs/d4_flight/$v
    [ -f $out/metrics.json ] && continue
    mkdir -p $out
    .venv/bin/python scripts/d4_flight.py --adapter runs/d3_lora_$v/step-106 --sensors $sensors --out $out \
        > $out/flight.log 2>&1
done
pkill -f 'Binaries/Linux/[A]irSimNH' || true
