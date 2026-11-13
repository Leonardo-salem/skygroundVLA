"""Score D5's grounding probe (#110) as single-shot locks (#77): right when the model gives one box whose centre lies
in the target's box. Prints each model's right-lock rate overall, by light and by target kind, the paired McNemar
test of the best against each other, the decision by the rule fixed on #110, and the chosen model's operator threshold
(mean token confidence, 95% right, as in D3) with its coverage."""

import argparse
import json
import os

from skyground_vla.metrics import paired, selective
from skyground_vla.metrics.tracking import lock

THRESHOLD = 70.0  # below this right-lock rate on the probe, a LoRA on simulator frames is trained (#110)


def rate(oks: list[bool], rows: list[dict], keep) -> str:
    sel = [ok for ok, r in zip(oks, rows, strict=True) if keep(r)]
    return f"{100 * sum(sel) / len(sel):.1f} ({sum(sel)}/{len(sel)})" if sel else "-"


def main():
    p = argparse.ArgumentParser(description="Score the D5 grounding probe.")
    p.add_argument("runs", nargs="+", help="eval.py output folders")
    args = p.parse_args()
    right, speed, conf = {}, {}, {}
    for run in args.runs:
        rows = [json.loads(line) for line in open(os.path.join(run, "predictions.jsonl"))]
        rows.sort(key=lambda r: r["id"])
        name = os.path.basename(run.rstrip("/"))
        right[name] = [lock(r["pred"], r["targets"][0]) == "right" for r in rows]
        conf[name] = [r["conf_mean"] for r in rows]
        speed[name] = json.load(open(os.path.join(run, "metrics.json"))).get("samples_per_s", 0)

        print(
            f"{name:10s} all {rate(right[name], rows, lambda r: True):16s} day {rate(right[name], rows, lambda r: r['light'] == 'day'):16s} "
            f"low {rate(right[name], rows, lambda r: r['light'] == 'low'):16s} painted {rate(right[name], rows, lambda r: r['kind'] == 'painted'):16s} "
            f"parked {rate(right[name], rows, lambda r: r['kind'] == 'parked')}"
        )
    best = max(right, key=lambda n: (sum(right[n]), speed[n]))
    for name in right:
        if name != best:
            t = paired.mcnemar(right[best], right[name])
            print(f"{best} vs {name}: {t['only_a']} / {t['only_b']}, p {t['p']:.3g}")
    share = 100 * sum(right[best]) / len(right[best])
    verdict = "use it" if share >= THRESHOLD else f"below {THRESHOLD:.0f}%: train a LoRA on simulator frames"
    print(f"decision: {best} ({share:.1f}% right locks): {verdict}")
    rc = selective.risk_coverage(conf[best], right[best])
    print(
        f"{best} operator threshold (mean confidence, 95% right): {rc['threshold']}, answers alone "
        f"{rc['coverage_at_target']}% of the time; AURC {rc['aurc']}, right at 50% / 80% coverage "
        f"{rc['acc_at_50']} / {rc['acc_at_80']}"
    )


if __name__ == "__main__":
    main()
