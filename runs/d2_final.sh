#!/usr/bin/env bash
# D2 pass test (#40, rule set before any D2 result): on the 701 val night expressions, RGB + thermal must beat RGB only in
# image-level accuracy by at least 1 point with a paired exact McNemar p < 0.05. If it passes, test is read once for
# both final models (the last step of each run). Then the speed of both (batch 1, merged, bf16).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/d2_final
last() { ls -d runs/$1/step-* | sort -t- -k2 -n | tail -1; }
.venv/bin/python - <<'PY'
import json
from skyground_vla.metrics import paired, refdrone
def rows(k):
    return sorted(map(json.loads, open(f"runs/d2_lora_{k}/final_val/predictions.jsonl")), key=lambda r: r["id"])
rows = {k: rows(k) for k in ("rgb", "rgbt")}
assert [r["id"] for r in rows["rgb"]] == [r["id"] for r in rows["rgbt"]]
night = {k: [r for r in v if r["illumination"] == "night"] for k, v in rows.items()}
acc = {k: refdrone.score(v)["acc_img"] for k, v in night.items()}
m = paired.mcnemar([r["correct"] for r in night["rgb"]], [r["correct"] for r in night["rgbt"]])
d = {"n": len(night["rgb"]), "acc_img": acc, "gain": round(acc["rgbt"] - acc["rgb"], 2), "mcnemar": m}
d["pass"] = d["gain"] >= 1 and m["p"] < 0.05
json.dump(d, open("runs/d2_final/decision.json", "w"), indent=1)
print(json.dumps(d))
PY
if .venv/bin/python -c "import json, sys; sys.exit(0 if json.load(open('runs/d2_final/decision.json'))['pass'] else 1)"; then
    for v in rgb rgbt; do
        sensors=$([ $v = rgb ] && echo "rgb" || echo "rgb tir")
        out=runs/d2_lora_$v/final_test
        [ -f $out/metrics.json ] && continue
        mkdir -p $out
        .venv/bin/python -m skyground_vla.eval --final --dataset dvref --split test --sensors $sensors \
            --adapter $(last d2_lora_$v) --answer plain --batch-size 32 --out $out > $out/eval.log 2>&1
    done
fi
for v in rgb rgbt; do
    sensors=$([ $v = rgb ] && echo "rgb" || echo "rgb tir")
    out=runs/d2_speed/$v
    [ -f $out/speed.json ] && continue
    mkdir -p $out
    .venv/bin/python -m skyground_vla.speed --dataset dvref --sensors $sensors --adapter $(last d2_lora_$v) \
        --answer plain --out $out > $out/speed.log 2>&1
done
