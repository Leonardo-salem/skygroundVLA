"""Where a model fails on RefDrone: by number of targets, target size, and kind of error.
Usage: python scripts/breakdown.py <predictions.jsonl> [--max-new-tokens 1024]

Sizes use COCO's area thresholds (32^2 and 96^2 px); RefDrone's code has no size split of its own, so these are not
the paper's Table 7 columns. Target recall counts a target as found when any predicted box has IoU >= 0.5 with it.
"""

import argparse
import json

from skyground_vla.metrics import refdrone

TARGET_BINS = ((0, 0), (1, 1), (2, 3), (4, 6), (7, 10), (11, 10**9))
SIZES = (("small", 0, 32**2), ("medium", 32**2, 96**2), ("large", 96**2, float("inf")))


def _bin_name(lo, hi):
    return str(lo) if lo == hi else f"{lo}+" if hi > 10**8 else f"{lo}-{hi}"


p = argparse.ArgumentParser()
p.add_argument("predictions")
p.add_argument("--max-new-tokens", type=int, default=1024)
args = p.parse_args()
with open(args.predictions) as f:
    rows = [json.loads(line) for line in f]

print(f"{'targets':8s} {'n':>5s} {'acc_img':>7s} {'f1_inst':>7s} {'boxes/target':>12s}")
for lo, hi in TARGET_BINS:
    sel = [r for r in rows if lo <= len(r["targets"]) <= hi]
    if not sel:
        continue
    s = refdrone.score(sel)
    n_t = sum(len(r["targets"]) for r in sel)
    n_p = sum(len(r["pred"] or []) for r in sel)
    ratio = f"{n_p / n_t:.2f}" if n_t else f"{n_p / len(sel):.2f}/expr"
    print(f"{_bin_name(lo, hi):8s} {len(sel):5d} {s['acc_img']:7.2f} {s['f1_inst']:7.2f} {ratio:>12s}")

kinds = {"right": 0, "unparsed": 0, "too many boxes": 0, "too few boxes": 0, "right count, wrong boxes": 0}
for r in rows:
    if r["correct"]:
        kinds["right"] += 1
    elif r["pred"] is None:
        kinds["unparsed"] += 1
    elif len(r["pred"]) > len(r["targets"]):
        kinds["too many boxes"] += 1
    elif len(r["pred"]) < len(r["targets"]):
        kinds["too few boxes"] += 1
    else:
        kinds["right count, wrong boxes"] += 1
limit = sum(r.get("new_tokens", 0) >= args.max_new_tokens for r in rows)
print("\n" + ", ".join(f"{k} {v}" for k, v in kinds.items()) + f"; at the token limit {limit}")

no_target = [r for r in rows if not r["targets"]]
if no_target:
    print(f"no-target: {sum(r['correct'] for r in no_target)} of {len(no_target)} answered with no box")

found = {name: [0, 0] for name, _, _ in SIZES}
for r in rows:
    if not r["targets"]:
        continue
    iou = refdrone.iou_matrix(r["pred"] or [], r["targets"])
    hit = iou.max(0) >= refdrone.IOU if len(r["pred"] or []) else [False] * len(r["targets"])
    for (x1, y1, x2, y2), h in zip(r["targets"], hit, strict=True):
        name = next(n for n, lo, hi in SIZES if lo <= (x2 - x1) * (y2 - y1) < hi)
        found[name][0] += int(h)
        found[name][1] += 1
print("target recall by size: " + ", ".join(f"{k} {100 * a / b:.1f}% of {b}" for k, (a, b) in found.items() if b))
