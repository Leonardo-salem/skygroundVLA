#!/usr/bin/env bash
# D3 find and track on M3OT val (#77): a model answers once on the start frame (eval.py, with confidence), the tracker
# chosen by #76's rule follows from its box for 5 s, and the operator threshold is chosen on val (#75). The D2 models
# also on the train scenes, by light (they never trained on M3OT). Then the speed of D3's models (#79).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/d3_find_track
ln -sfn ../data/runs/d3_find_track runs/d3_find_track
# #76: the most val episodes surviving 5 s; all trackers run far faster than 10 fps, ties go to the faster one
tracker=$(.venv/bin/python - <<'PY'
import json
m = {k: json.load(open(f"runs/d3_tracker/val_{k}/metrics.json")) for k in ("sam2.1-tiny", "sam2.1-small", "csrt")}
print(max(m, key=lambda k: (m[k]["survived"], -m[k]["ms_per_frame"])))
PY
)
echo "tracker: $tracker" > runs/d3_find_track/tracker.txt
ev() {
    name=$1 split=$2 adapter=$3
    shift 3
    out=runs/d3_find_track/eval_${split}_$name
    [ -f $out/metrics.json ] && return
    mkdir -p $out
    .venv/bin/python -m skyground_vla.eval --dataset m3ot --split $split --adapter $adapter --answer plain \
        --batch-size 32 --out $out "$@" > $out/eval.log 2>&1
}
follow() {
    name=$1 split=$2 seeds=$3
    out=runs/d3_find_track/${split}_$name
    [ -f $out/metrics.json ] && return
    mkdir -p $out
    .venv/bin/python -m skyground_vla.track --method $tracker --split $split --seeds $seeds --out $out \
        > $out/track.log 2>&1
}
follow d3_rgbt val runs/d3_lora_rgbt/final_val/predictions.jsonl
follow d3_rgb val runs/d3_lora_rgb/final_val/predictions.jsonl
for split in val train; do
    ev d2_rgbt $split runs/d2_lora_rgbt/step-4206 --sensors rgb tir
    ev d2_rgb $split runs/d2_lora_rgb/step-4206 --sensors rgb
    follow d2_rgbt $split runs/d3_find_track/eval_${split}_d2_rgbt/predictions.jsonl
    follow d2_rgb $split runs/d3_find_track/eval_${split}_d2_rgb/predictions.jsonl
done
for v in rgbt rgb; do
    out=runs/d3_find_track/speed_d3_$v
    [ -f $out/metrics.json ] && continue
    mkdir -p $out
    sensors=$([ $v = rgb ] && echo "rgb" || echo "rgb tir")
    .venv/bin/python -m skyground_vla.speed --dataset m3ot --split val --limit 100 --adapter runs/d3_lora_$v/step-106 \
        --answer plain --sensors $sensors --out $out > $out/speed.log 2>&1
done
