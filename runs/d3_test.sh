#!/usr/bin/env bash
# D3 test (#77), read once for the final system: the M3OT LoRA (RGB + thermal; RGB only next to it, as in D2), SAM 2.1
# tiny (#76), and the confidence and operator threshold each model got on val (runs/d3_find_track/val_d3_*). Also the
# tracker seeded with the true box, the upper bound.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/d3_test
ln -sfn ../data/runs/d3_test runs/d3_test
tracker=$(sed 's/^tracker: //' runs/d3_find_track/tracker.txt)
for v in rgbt rgb; do
    sensors=$([ $v = rgb ] && echo "rgb" || echo "rgb tir")
    out=runs/d3_test/eval_d3_$v
    if [ ! -f $out/metrics.json ]; then
        mkdir -p $out
        .venv/bin/python -m skyground_vla.eval --dataset m3ot --split test --final --adapter runs/d3_lora_$v/step-106 \
            --answer plain --batch-size 32 --sensors $sensors --out $out > $out/eval.log 2>&1
    fi
    # no threshold reached on val (None) means every query goes to the operator: 1.01 is above any confidence
    read -r kind threshold < <(.venv/bin/python -c "
import json; m = json.load(open('runs/d3_find_track/val_d3_$v/metrics.json'))
print(m['confidence'], 1.01 if m['threshold'] is None else m['threshold'])")
    out=runs/d3_test/d3_$v
    [ -f $out/metrics.json ] && continue
    mkdir -p $out
    .venv/bin/python -m skyground_vla.track --method $tracker --split test --final \
        --seeds runs/d3_test/eval_d3_$v/predictions.jsonl --confidence $kind --threshold $threshold --out $out \
        > $out/track.log 2>&1
done
out=runs/d3_test/truth_$tracker
if [ ! -f $out/metrics.json ]; then
    mkdir -p $out
    .venv/bin/python -m skyground_vla.track --method $tracker --split test --final --out $out > $out/track.log 2>&1
fi
