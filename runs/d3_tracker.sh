#!/usr/bin/env bash
# D3 tracker choice (#76): each tracker seeded with the true box of every val and train-scene query target, followed
# for 5 s on the RGB frames. Rule (#76): the highest share of episodes that survive the 5 s on val, unless too slow
# for 10 fps next to the grounding model; then the fastest within 5 points of it.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/runs/d3_tracker
ln -sfn ../data/runs/d3_tracker runs/d3_tracker
for split in val train; do
    for method in sam2.1-tiny sam2.1-small csrt; do
        out=runs/d3_tracker/${split}_$method
        [ -f $out/metrics.json ] && continue
        mkdir -p $out
        .venv/bin/python -m skyground_vla.track --method $method --split $split --out $out > $out/track.log 2>&1
    done
done
