"""Compare two runs on the same samples: RefDrone columns of each and a paired McNemar test on image-level
correctness. Usage: python scripts/compare.py <a.jsonl> <b.jsonl> (predictions.jsonl or <split>-step<N>.jsonl)."""

import json
import sys

from skyground_vla.metrics import paired, refdrone


def _rows(path):
    with open(path) as f:
        return sorted(map(json.loads, f), key=lambda r: (r["split"], r["id"]))


a, b = _rows(sys.argv[1]), _rows(sys.argv[2])
assert [(r["split"], r["id"]) for r in a] == [(r["split"], r["id"]) for r in b], "the runs scored different samples"
cols = ("f1_inst", "acc_inst", "f1_img", "acc_img")
sa, sb = refdrone.score(a), refdrone.score(b)
print(f"n {len(a)}")
for c in cols:
    print(f"{c:9s} {sa[c]:6.2f} {sb[c]:6.2f} {sb[c] - sa[c]:+6.2f}")
m = paired.mcnemar([r["correct"] for r in a], [r["correct"] for r in b])
print(f"image-level McNemar: only a right {m['only_a']}, only b right {m['only_b']}, p {m['p']:.4g}")
