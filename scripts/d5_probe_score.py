"""Score D5's grounding probe (#110) as single-shot locks (#77): right when the model gives one box whose centre lies
in the target's box. Prints each model's right-lock rate overall, by light and by target kind, the paired McNemar
test of the best against each other, and the first decision fixed on #110 (target frames only).

With --empty (each model's run on the frames without the target, in the same order), it also prints how often each
model answers "none" there and applies #110's second rule: over all frames (right lock with a target, "none"
without), the best model replaces the base model only if McNemar against it gives p < 0.05. The operator threshold
(mean token confidence, 95% right, as in D3) is chosen for the model kept, over all its frames."""

import argparse
import json
import os

from skyground_vla.metrics import paired, selective
from skyground_vla.metrics.tracking import lock

THRESHOLD = 70.0  # below this right-lock rate on the probe, a LoRA on simulator frames is trained (#110)
BASE = "zs_rgb"  # the base model's run, kept unless another beats it over all frames (#110)


def rate(oks: list[bool], rows: list[dict], keep) -> str:
    sel = [ok for ok, r in zip(oks, rows, strict=True) if keep(r)]
    return f"{100 * sum(sel) / len(sel):.1f} ({sum(sel)}/{len(sel)})" if sel else "-"


def load(run: str) -> list[dict]:
    rows = [json.loads(line) for line in open(os.path.join(run, "predictions.jsonl"))]
    return sorted(rows, key=lambda r: r["id"])


def right(rows: list[dict]) -> list[bool]:
    """A right lock on a frame with a target, "none" on one without."""
    out = []
    for r in rows:
        x = lock(r["pred"], r["targets"][0] if r["targets"] else None)
        out.append(x == "right" or (not r["targets"] and x == "none"))
    return out


def threshold(name: str, conf: list[float], ok: list[bool]) -> None:
    rc = selective.risk_coverage(conf, ok)
    print(
        f"{name} operator threshold (mean confidence, 95% right, {len(ok)} frames): {rc['threshold']}, answers alone "
        f"{rc['coverage_at_target']}% of the time; AURC {rc['aurc']}, right at 50% / 80% coverage "
        f"{rc['acc_at_50']} / {rc['acc_at_80']}"
    )


def main():
    p = argparse.ArgumentParser(description="Score the D5 grounding probe.")
    p.add_argument("runs", nargs="+", help="eval.py output folders, frames with the target")
    p.add_argument("--empty", nargs="+", help="eval.py output folders, frames without the target, same order")
    args = p.parse_args()
    names = [os.path.basename(r.rstrip("/")) for r in args.runs]
    ok, conf, speed = {}, {}, {}
    for name, run in zip(names, args.runs, strict=True):
        rows = load(run)
        ok[name] = right(rows)
        conf[name] = [r["conf_mean"] for r in rows]
        speed[name] = json.load(open(os.path.join(run, "metrics.json"))).get("samples_per_s", 0)
        print(
            f"{name:10s} all {rate(ok[name], rows, lambda r: True):16s} "
            f"day {rate(ok[name], rows, lambda r: r['light'] == 'day'):16s} "
            f"low {rate(ok[name], rows, lambda r: r['light'] == 'low'):16s} "
            f"painted {rate(ok[name], rows, lambda r: r['kind'] == 'painted'):16s} "
            f"parked {rate(ok[name], rows, lambda r: r['kind'] == 'parked')}"
        )
    best = max(names, key=lambda n: (sum(ok[n]), speed[n]))
    for name in names:
        if name != best:
            t = paired.mcnemar(ok[best], ok[name])
            print(f"{best} vs {name}: {t['only_a']} / {t['only_b']}, p {t['p']:.3g}")
    share = 100 * sum(ok[best]) / len(ok[best])
    verdict = "use it" if share >= THRESHOLD else f"below {THRESHOLD:.0f}%: train a LoRA on simulator frames"
    print(f"decision on target frames: {best} ({share:.1f}% right locks): {verdict}")
    threshold(best, conf[best], ok[best])
    if not args.empty:
        return

    print("over all frames (right lock with a target, none without):")
    for name, run in zip(names, args.empty, strict=True):
        rows = load(run)
        none = right(rows)
        print(f"{name:10s} without the target: none {rate(none, rows, lambda r: True)}", end="; ")
        ok[name] = ok[name] + none
        conf[name] = conf[name] + [r["conf_mean"] for r in rows]
        print(f"all frames {100 * sum(ok[name]) / len(ok[name]):.1f} ({sum(ok[name])}/{len(ok[name])})")
    best = max(names, key=lambda n: (sum(ok[n]), speed[n]))
    kept = BASE
    if best != BASE:
        t = paired.mcnemar(ok[best], ok[BASE])
        print(f"{best} vs {BASE}: {t['only_a']} / {t['only_b']}, p {t['p']:.3g}")
        kept = best if t["p"] < 0.05 else BASE
    print(f"decision over all frames: {kept}")
    threshold(kept, conf[kept], ok[kept])


if __name__ == "__main__":
    main()
