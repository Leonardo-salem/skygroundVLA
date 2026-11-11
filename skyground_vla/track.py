import argparse
import json
import os
import time

import torch
from PIL import Image

from skyground_vla import tracking
from skyground_vla.data import m3ot
from skyground_vla.metrics import selective
from skyground_vla.metrics import tracking as scoring


def main():
    p = argparse.ArgumentParser(description="Follow M3OT query targets, seeded with the true box or a model's answer.")
    p.add_argument("--method", choices=tracking.METHODS, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--seeds", help="a model's predictions.jsonl on this split (eval.py); default: the true boxes")
    p.add_argument("--confidence", choices=selective.KINDS, help="with --seeds and --threshold: the confidence used")
    p.add_argument("--threshold", type=float, help="with --seeds: ask the operator below it (default: chosen here)")
    p.add_argument("--final", action="store_true", help="required for test: final system only, read once")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.split == "test" and not args.final:
        p.error("test is read once for the final system; pass --final")
    if (args.threshold is None) != (args.confidence is None):
        p.error("--threshold and --confidence go together")

    if args.seeds:
        # only the split's current queries (a predictions file can predate a change to them, #88)
        current = {q["id"] for q in m3ot.load(args.split)}
        episodes = [e for e in map(json.loads, open(args.seeds)) if e["id"] in current]
    else:
        # one episode per target and start frame (two expressions can name the same one)
        unique = {(q["sequence"], q["frame"], q["track"]): q for q in m3ot.load(args.split) if q["targets"]}
        episodes = [q | {"pred": q["targets"]} for _, q in sorted(unique.items())]
    tracks = {name: m3ot.tracks(name, args.split) for name in {e["sequence"] for e in episodes}}
    rows, seconds, frames_done = [], 0.0, 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for e in episodes:
        name, start, pred = e["sequence"], e["frame"], e["pred"]
        span = range(start, start + m3ot.FOLLOW + 1)
        truths = [tracks[name][f][e["track"]] for f in span] if e["targets"] else None
        row = {k: e[k] for k in ("id", "sequence", "frame", "track", "illumination", "conf_mean", "conf_min") if k in e}
        row["lock"] = scoring.lock(pred, truths[0] if truths else None)
        if truths and row["lock"] in ("right", "wrong"):
            frames = [Image.open(m3ot.frame_paths(name, args.split, f)["rgb"]).convert("RGB") for f in span]
            t0 = time.time()
            boxes = tracking.follow(args.method, frames, pred[0])
            seconds += time.time() - t0
            frames_done += len(frames) - 1
            row |= {"boxes": boxes} | scoring.survival(boxes, truths)
        rows.append(row)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "tracks.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by = {}
    for r in rows:
        by.setdefault(r["illumination"], []).append(r)
    m = {**vars(args), "ms_per_frame": round(1000 * seconds / max(frames_done, 1), 1)}
    if torch.cuda.is_available():
        m["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if not args.seeds:
        m |= scoring.summary(rows) | {"by": {k: scoring.summary(v) for k, v in sorted(by.items())}}
    else:
        right = [scoring.right(r) for r in rows]
        m["selective"] = {k: selective.risk_coverage([r[f"conf_{k}"] for r in rows], right) for k in selective.KINDS}
        kind = args.confidence or min(selective.KINDS, key=lambda k: m["selective"][k]["aurc"])
        threshold = args.threshold if args.threshold is not None else m["selective"][kind]["threshold"]
        m |= {"confidence": kind, "threshold": threshold, "always_answer": scoring.outcome(rows, kind, 0.0)}
        m["at_threshold"] = scoring.outcome(rows, kind, threshold)
        m["by"] = {k: scoring.outcome(v, kind, threshold) for k, v in sorted(by.items())}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    print(json.dumps({k: v for k, v in m.items() if k not in vars(args)}))


if __name__ == "__main__":
    main()
