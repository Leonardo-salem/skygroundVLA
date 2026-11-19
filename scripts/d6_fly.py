"""Fly D5's episodes in a running AirSimNH with D6's VLA agent (#126): the model names one word per step, base or
with a LoRA adapter. Scored by the suite's rule (#109) and written in the D5 runner's format (episodes.jsonl,
metrics.json), so scripts/d5_score.py compares D6 with D5 on the same episodes. Rerun on the same --out, it keeps
the flights already recorded and flies the rest.

    scripts/airsim.sh AirSimNH && PYTHONPATH=. .venv/bin/python scripts/d6_fly.py --split val \
        --adapter runs/d6_sft/step-400 --sensors rgb tir --out data/runs/d6_val/sft
"""

import argparse
import json
import math
import os
import statistics
import time

from skyground_vla import inference
from skyground_vla.agents import vla
from skyground_vla.scenarios import airsim_nh as nh
from skyground_vla.sim import airsim as sim


def main():
    p = argparse.ArgumentParser(description="Fly D5 episodes with the D6 VLA agent.")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--ids", nargs="*", help="only these episode ids")
    p.add_argument("--flights", type=int, default=1, help="times each episode is flown")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter")
    p.add_argument("--sensors", nargs="+", default=["rgb", "tir"])
    p.add_argument("--max-pixels", type=int, default=1_000_000)
    p.add_argument("--final", action="store_true", help="required for test")
    p.add_argument("--trace", action="store_true", help="save every step's RGB frame and word")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.split == "test" and not args.final:
        p.error("test is flown once for the final model; pass --final")
    os.makedirs(args.out, exist_ok=True)
    folder = os.path.dirname(nh.__file__)
    episodes = [json.loads(line) for line in open(os.path.join(folder, f"airsim_nh_{args.split}.jsonl"))]
    if args.ids:
        episodes = [e for e in episodes if e["id"] in set(args.ids)]

    model = inference.load_model(args.model, args.adapter)
    processor = inference.load_processor(args.model, args.max_pixels)

    def decide(sample):
        t0 = time.perf_counter()
        (a,) = inference.predict(model, processor, [sample], 1, 8, "action", 1.0, tuple(args.sensors))
        return {"word": a["pred"], "raw": a["raw"], "seconds": time.perf_counter() - t0}

    client = sim.connect()
    path = os.path.join(args.out, "episodes.jsonl")
    records = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
    done = {(r["id"], r["flight"]) for r in records}
    out = open(path, "a")
    for e in episodes:
        for flight in range(args.flights):
            if (e["id"], flight) in done:
                continue
            nh.setup(client, e)
            counter = [0]

            def frames(episode=e, counter=counter):
                f = sim.frames(client, ("rgb", "tir"))
                if episode["light"] == "low":
                    counter[0] += 1
                    f["rgb"] = nh.low_light(f["rgb"], seed=counter[0])
                return f

            trace = None
            if args.trace:
                tdir = os.path.join(args.out, "trace", f"{e['id']}_{flight}")
                os.makedirs(tdir, exist_ok=True)
                steps = open(os.path.join(tdir, "steps.jsonl"), "w")
                count = [0]

                def trace(t, f, word, tdir=tdir, steps=steps, count=count):
                    pose = client.simGetVehiclePose()
                    k = count[0]
                    count[0] += 1
                    f["rgb"].save(os.path.join(tdir, f"{k:05d}.jpg"), quality=90)
                    pos, q = pose.position, pose.orientation
                    row = {"t": round(t, 3), "xyz": [pos.x_val, pos.y_val, pos.z_val]}
                    row |= {"q": [q.w_val, q.x_val, q.y_val, q.z_val], "word": word, "frame": f"{k:05d}.jpg"}
                    steps.write(json.dumps(row) + "\n")
                    steps.flush()

            events = []
            stamp = client.simGetCollisionInfo().time_stamp
            rec = vla.fly(client, e, decide, frames, nh.TIME_LIMIT_S, events.append, trace)
            col = client.simGetCollisionInfo()
            collided = bool(col.has_collided and col.time_stamp > stamp)
            pos = client.getMultirotorState().kinematics_estimated.position
            tp = client.simGetObjectPose(nh.target_name(client, e)).position
            drone, target = (pos.x_val, pos.y_val, pos.z_val), (tp.x_val, tp.y_val, tp.z_val)
            ok = nh.success(drone, target, rec["finished"], collided, rec["seconds"])
            rec.update(
                {
                    "id": e["id"],
                    "task": e["task"],
                    "light": e["light"],
                    "flight": flight,
                    "success": ok,
                    "collided": collided,
                    "distance_m": round(math.dist(drone, target), 2),
                    "events": events,
                }
            )
            records.append(rec)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(
                f"{e['id']:22s} flight {flight}  {'SUCCESS' if ok else 'fail   '}  {rec['seconds']:6.1f} s  "
                f"distance {rec['distance_m']:5.1f} m  calls {rec['model_calls']}  invalid {rec['invalid']}  "
                f"words {rec['words']}",
                flush=True,
            )

    def rate(rows):
        return round(100 * sum(r["success"] for r in rows) / len(rows), 1) if rows else None

    lat = [s for r in records for s in r["model_s"]]
    summary = {
        **vars(args),
        "flights": len(records),
        "success": rate(records),
        "by_task": {t: rate([r for r in records if r["task"] == t]) for t in nh.TASKS},
        "by_light": {lt: rate([r for r in records if r["light"] == lt]) for lt in nh.LIGHTS},
        "seconds_median": statistics.median(r["seconds"] for r in records) if records else None,
        "collisions": sum(r["collided"] for r in records),
        "model_calls_mean": round(statistics.mean(r["model_calls"] for r in records), 2) if records else None,
        "invalid_mean": round(statistics.mean(r["invalid"] for r in records), 2) if records else None,
        "model_s_median": round(statistics.median(lat), 3) if lat else None,
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("flights", "success", "by_task", "by_light", "collisions")}), flush=True)


if __name__ == "__main__":
    main()
