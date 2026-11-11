#!/usr/bin/env bash
# D3 LoRA on M3OT train queries (#83), each from the D2 final adapter of the same input: #13's recipe, effective batch 16
# as 4 x 4, 2 epochs, the full val (111) every 20 steps. A run starts only if its smoke test's loss drops and more than
# 90% of the smoke's answers parse. Then the last step (the final checkpoint, by #83's rule) on the full val with eval.py.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common="--dataset m3ot --eval-splits val --batch-size 4 --grad-accum 4"
run() {
    name=$1 init=$2
    shift 2
    [ -f runs/smoke_$name/val-step30.jsonl ] || scripts/smoke.sh $name $common --init-adapter $init "$@"
    .venv/bin/python - runs/smoke_$name <<'PY'
import json, sys
rows = [json.loads(line) for line in open(f"{sys.argv[1]}/metrics.jsonl")]
loss = [r["loss"] for r in rows if "loss" in r]
val = [r["eval"]["val"] for r in rows if "eval" in r][-1]
ok = loss[-1] < loss[0] and val["parse"] > 90
print(json.dumps({"smoke": sys.argv[1], "loss": [loss[0], loss[-1]], "parse": val["parse"], "pass": ok}))
sys.exit(0 if ok else 1)
PY
    mkdir -p data/runs/$name
    ln -sfn ../data/runs/$name runs/$name
    .venv/bin/python -m skyground_vla.train --out runs/$name $common --init-adapter $init --eval-every 20 \
        --save-every 20 --resume "$@" >> runs/$name/train.log 2>&1
    last=$(ls -d runs/$name/step-* | sort -t- -k2 -n | tail -1)
    [ -f runs/$name/final_val/metrics.json ] && return
    mkdir -p runs/$name/final_val
    .venv/bin/python -m skyground_vla.eval --dataset m3ot --split val --adapter $last --answer plain --batch-size 32 \
        --out runs/$name/final_val "$@" > runs/$name/final_val/eval.log 2>&1
}
run d3_lora_rgbt runs/d2_lora_rgbt/step-4206 --sensors rgb tir
run d3_lora_rgb runs/d2_lora_rgb/step-4206 --sensors rgb
