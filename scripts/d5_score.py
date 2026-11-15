"""Score D5 runs (#114): success with a 95% Wilson interval, overall, per task and per light; time to success,
collisions, model calls, operator questions and seconds per model answer; and, with two runs on the same episodes,
the paired exact McNemar test over (episode, flight) and #114's pass rule (the first run at least 25 points above
the second, p < 0.05).

    PYTHONPATH=. .venv/bin/python scripts/d5_score.py data/runs/d5_test/modular data/runs/d5_test/direct
"""

import argparse
import json
import math
import os
import statistics

from skyground_vla.metrics import paired
from skyground_vla.scenarios import airsim_nh as nh

MARGIN = 25.0  # points above the baseline needed to pass (#114)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a share k / n, in percent."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, 100 * (centre - half)), 1), round(min(100.0, 100 * (centre + half)), 1))


def share(rows: list[dict]) -> str:
    k, n = sum(r["success"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    return f"{100 * k / n:5.1f} [{lo:4.1f}, {hi:4.1f}] ({k}/{n})" if n else "-"


def report(name: str, rows: list[dict]) -> None:
    print(f"{name}: {len(rows)} flights")
    print(f"  all            {share(rows)}")
    for task in nh.TASKS:
        print(f"  {task:14s} {share([r for r in rows if r['task'] == task])}")
    for light in nh.LIGHTS:
        print(f"  {light:14s} {share([r for r in rows if r['light'] == light])}")
    won = [r["seconds"] for r in rows if r["success"]]
    lat = [s for r in rows for s in r.get("model_s", [])]
    print(
        f"  seconds to success (median) {round(statistics.median(won), 1) if won else '-'}; collisions "
        f"{sum(r['collided'] for r in rows)}; model calls {statistics.mean(r['model_calls'] for r in rows):.1f}; "
        f"operator questions {statistics.mean(r.get('operator_asks', 0) for r in rows):.1f}; seconds per model "
        f"answer (median) {round(statistics.median(lat), 3) if lat else '-'}"
    )


def load(run: str) -> dict:
    rows = [json.loads(line) for line in open(os.path.join(run, "episodes.jsonl"))]
    return {(r["id"], r["flight"]): r for r in rows}


def main():
    p = argparse.ArgumentParser(description="Score D5 runs.")
    p.add_argument("runs", nargs="+", help="d5_fly.py output folders: the agent, then the baseline")
    args = p.parse_args()
    runs = [load(r) for r in args.runs]
    for run, rows in zip(args.runs, runs, strict=True):
        report(os.path.basename(run.rstrip("/")), list(rows.values()))
    if len(runs) == 2:
        keys = sorted(set(runs[0]) & set(runs[1]))
        a = [runs[0][k]["success"] for k in keys]
        b = [runs[1][k]["success"] for k in keys]
        t = paired.mcnemar(a, b)
        gap = 100 * (sum(a) - sum(b)) / len(keys)
        verdict = "passes" if gap >= MARGIN and t["p"] < 0.05 else "does not pass"
        print(f"paired over {len(keys)} flights: {t['only_a']} / {t['only_b']}, p {t['p']:.3g}; gap {gap:.1f} points")
        print(f"#114: the first run {verdict} (needs {MARGIN:.0f} points and p < 0.05)")


if __name__ == "__main__":
    main()
