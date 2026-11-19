"""Record D6's expert demonstrations (#124, #125) in a running AirSimNH. Candidate training episodes come in seed
order with the tasks interleaved (a run stopped early is still balanced); each is set up and flown by the privileged
expert, and kept when the expert succeeds by the suite's rule (#109). A kept episode's steps are written to
<out>/<id>/: steps.jsonl (state, target, box, word and velocity labels) and the frames, RGB as JPEG (low light is
not applied: the darkening, nh.low_light, is applied when the data is read) and synthetic thermal as PNG. Every
episode tried gets a line in <out>/episodes.jsonl; rerun on the same --out, it goes on from there.

    scripts/airsim.sh AirSimNH && PYTHONPATH=. .venv/bin/python scripts/d6_record.py --per-task 250 \
        --out data/d6/expert/pilot
"""

import argparse
import collections
import json
import math
import os
import time

import numpy as np

from skyground_vla.agents import expert
from skyground_vla.scenarios import airsim_nh as nh
from skyground_vla.sim import airsim as sim


def save(folder: str, steps: list[dict]) -> None:
    """Write an episode's steps and frames."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "steps.jsonl"), "w") as f:
        for k, s in enumerate(steps):
            frames = s.pop("frames")
            s["rgb"], s["tir"] = f"rgb_{k:04d}.jpg", f"tir_{k:04d}.png"
            frames["rgb"].save(os.path.join(folder, s["rgb"]), quality=90)
            frames["tir"].convert("L").save(os.path.join(folder, s["tir"]))
            f.write(json.dumps(s) + "\n")


def main():
    p = argparse.ArgumentParser(description="Record D6's expert demonstrations.")
    p.add_argument("--per-task", type=int, default=250, help="kept episodes per task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ids", nargs="*", help="only these candidate ids")
    p.add_argument(
        "--suite",
        choices=["val"],
        help="fly the suite's own val episodes instead of training candidates: the expert's ceiling on what the "
        "policy is judged on; nothing is written but the episode records",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args()

    inventory = nh.load_inventory()
    whole = float(np.median([c["pixels"] for c in inventory["cars"]]))  # a car's pixels from 30 m
    folder = os.path.dirname(nh.__file__)
    val = [json.loads(line) for line in open(os.path.join(folder, "airsim_nh_val.jsonl"))]
    exclude = tuple(sorted({e["target"]["name"] for e in val if e["target"]["kind"] == "parked"}))
    candidates = nh.episodes(inventory, "train", args.seed, per_task=6 * args.per_task, exclude=exclude)
    # the generator lets approach and track starts stray up to 10 m from a street point: none on the test side
    candidates = [e for e in candidates if nh.in_split(e["start"][1], "train")]
    candidates.sort(key=lambda e: (int(e["id"].rsplit("-", 1)[1]), nh.TASKS.index(e["task"])))
    if args.suite:
        candidates = [json.loads(line) for line in open(os.path.join(folder, f"airsim_nh_{args.suite}.jsonl"))]
    if args.ids:
        candidates = [e for e in candidates if e["id"] in set(args.ids)]

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "episodes.jsonl")
    records = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
    tried = {r["id"] for r in records}
    kept = collections.Counter(r["task"] for r in records if r["kept"])
    out = open(path, "a")
    client = sim.connect()

    def frames():
        return sim.frames(client, ("rgb", "tir"))

    for e in candidates:
        if e["id"] in tried or (not args.suite and kept[e["task"]] >= args.per_task):
            continue
        if not args.suite and all(kept[t] >= args.per_task for t in nh.TASKS):
            break
        wall = time.time()
        row = {"id": e["id"], "task": e["task"], "light": e["light"], "episode": e}
        try:
            nh.setup(client, e)
        except RuntimeError as err:
            row.update({"kept": False, "error": str(err)})
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{e['id']:24s} setup failed: {err}", flush=True)
            continue

        def target_pixels(episode=e):
            mask = nh.target_mask(client, episode)
            ys, xs = np.nonzero(mask)
            box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
            return box, int(mask.sum())

        steps = []
        stamp = client.simGetCollisionInfo().time_stamp
        rec = expert.fly(client, e, frames, target_pixels, whole, nh.TIME_LIMIT_S, steps.append)
        col = client.simGetCollisionInfo()
        collided = bool(col.has_collided and col.time_stamp > stamp)
        pos = client.getMultirotorState().kinematics_estimated.position
        tp = client.simGetObjectPose(nh.target_name(client, e)).position
        drone, target = (pos.x_val, pos.y_val, pos.z_val), (tp.x_val, tp.y_val, tp.z_val)
        ok = nh.success(drone, target, rec["finished"], collided, rec["seconds"])
        if ok and not args.suite:
            save(os.path.join(args.out, e["id"]), steps)
        kept[e["task"]] += ok
        row.update(
            {
                **rec,
                "success": ok,
                "kept": ok,
                "collided": collided,
                "distance_m": round(math.dist(drone, target), 2),
                "wall_s": round(time.time() - wall, 1),
            }
        )
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(
            f"{e['id']:24s} {'kept  ' if ok else 'failed'} {rec['seconds']:6.1f} s  {rec['steps']:3d} steps  "
            f"distance {row['distance_m']:5.1f} m  wall {row['wall_s']:5.1f} s  kept {dict(kept)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
