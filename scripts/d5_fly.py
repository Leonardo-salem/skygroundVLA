"""Fly D5's episodes in a running AirSimNH with the modular agent (#112) or the untuned direct-control baseline
(#113, --agent direct) and score them by the suite's rule (#109):
success when the drone ends within 5 m of the target's centre, having declared finished, under the time limit,
without a collision. Writes one record per flight (episodes.jsonl) and a summary (metrics.json). Rerun on the same
--out, it keeps the flights already recorded and flies the rest.

    scripts/airsim.sh AirSimNH && PYTHONPATH=. .venv/bin/python scripts/d5_fly.py --split val \
        --adapter runs/d3_lora_rgbt/step-106 --sensors rgb tir --threshold 0.7 --out runs/d5_val/x
"""

import argparse
import json
import math
import os
import statistics
import time

import numpy as np

from skyground_vla import inference
from skyground_vla.agents import direct, modular
from skyground_vla.metrics.selective import confidence
from skyground_vla.scenarios import airsim_nh as nh
from skyground_vla.sim import airsim as sim

MARK = 255


def target_box(client, episode):
    """The target's visible box in the downward camera now, from its own segmentation ID (for the operator)."""
    name = nh.target_name(client, episode)
    client.simSetSegmentationObjectID(".*", 0, True)
    client.simSetSegmentationObjectID(name, MARK, False)
    time.sleep(0.15)
    ids = np.asarray(sim.frames(client, ("tir",))["tir"])[:, :, 0]
    sim.set_heat(client)
    if episode["target"]["kind"] == "spawned":
        client.simSetSegmentationObjectID(name, nh.HEAT, False)
    ys, xs = np.nonzero(ids == MARK)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if len(xs) else None


def main():
    p = argparse.ArgumentParser(description="Fly D5 episodes with the modular agent.")
    p.add_argument("--agent", default="modular", choices=["modular", "direct"])
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--ids", nargs="*", help="only these episode ids")
    p.add_argument("--flights", type=int, default=1, help="times each episode is flown")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter")
    p.add_argument("--answer", default="plain")
    p.add_argument("--sensors", nargs="+", default=["rgb", "tir"])
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--max-pixels", type=int, default=1_000_000)
    p.add_argument("--threshold", type=float, default=0.0, help="mean confidence to act alone (#110), modular agent")
    p.add_argument("--autonomous", action="store_true", help="act on every answer, never ask the operator")
    p.add_argument("--final", action="store_true", help="required for test")
    p.add_argument("--out", required=True)
    p.add_argument("--trace", action="store_true", help="modular agent: save every control step (pose, box, frame)")
    args = p.parse_args()
    if args.split == "test" and not args.final:
        p.error("test is flown once for the final agent; pass --final")
    os.makedirs(args.out, exist_ok=True)
    episodes = [
        json.loads(line) for line in open(os.path.join(os.path.dirname(nh.__file__), f"airsim_nh_{args.split}.jsonl"))
    ]
    if args.ids:
        episodes = [e for e in episodes if e["id"] in set(args.ids)]

    model = inference.load_model(args.model, args.adapter)
    processor = inference.load_processor(args.model, args.max_pixels)

    def ground(frames, expr):
        sample = {"sensors": {s: frames[s] for s in args.sensors}, "expr": expr}
        t0 = time.perf_counter()
        (ans,) = inference.predict(model, processor, [sample], 1, 64, args.answer, args.scale, tuple(args.sensors))
        return {
            "pred": ans["pred"],
            "conf": confidence(ans["token_logprobs"], "mean"),
            "raw": ans["raw"],
            "seconds": time.perf_counter() - t0,
        }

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

            def on_target(box, episode=e):
                truth = target_box(client, episode)
                if truth is None:
                    return False
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                return truth[0] <= cx <= truth[2] and truth[1] <= cy <= truth[3]

            stamp = client.simGetCollisionInfo().time_stamp
            events = []
            trace = None
            if args.trace:
                folder = os.path.join(args.out, "trace", f"{e['id']}_{flight}")
                os.makedirs(folder, exist_ok=True)
                steps = open(os.path.join(folder, "steps.jsonl"), "w")
                count = [0]

                def trace(t, f, box, folder=folder, steps=steps, count=count):
                    pose = client.simGetVehiclePose()
                    p, q = pose.position, pose.orientation
                    k = count[0]
                    count[0] += 1
                    f["rgb"].save(os.path.join(folder, f"{k:05d}.jpg"), quality=90)
                    row = {
                        "t": round(t, 3),
                        "xyz": [p.x_val, p.y_val, p.z_val],
                        "q": [q.w_val, q.x_val, q.y_val, q.z_val],
                    }
                    steps.write(json.dumps({**row, "box": box, "frame": f"{k:05d}.jpg"}) + "\n")

            if args.agent == "modular":
                rec = modular.fly(
                    client,
                    e,
                    ground,
                    args.threshold,
                    not args.autonomous,
                    on_target,
                    frames,
                    nh.TIME_LIMIT_S,
                    events.append,
                    trace,
                )
            else:
                rec = direct.fly(client, e, model, processor, frames, nh.TIME_LIMIT_S, events.append)
            col = client.simGetCollisionInfo()
            collided = bool(col.has_collided and col.time_stamp > stamp)
            p = client.getMultirotorState().kinematics_estimated.position
            tp = client.simGetObjectPose(nh.target_name(client, e)).position
            drone, target = (p.x_val, p.y_val, p.z_val), (tp.x_val, tp.y_val, tp.z_val)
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
                f"distance {rec['distance_m']:5.1f} m  calls {rec['model_calls']}  asks {rec['operator_asks']}",
                flush=True,
            )

    def rate(rows):
        return round(100 * sum(r["success"] for r in rows) / len(rows), 1) if rows else None

    lat = [s for r in records for s in r["model_s"]]
    summary = {
        **{k: v for k, v in vars(args).items()},
        "flights": len(records),
        "success": rate(records),
        "by_task": {t: rate([r for r in records if r["task"] == t]) for t in nh.TASKS},
        "by_light": {lt: rate([r for r in records if r["light"] == lt]) for lt in nh.LIGHTS},
        "seconds_median": statistics.median(r["seconds"] for r in records) if records else None,
        "collisions": sum(r["collided"] for r in records),
        "model_calls_mean": round(statistics.mean(r["model_calls"] for r in records), 2) if records else None,
        "operator_asks_mean": round(statistics.mean(r["operator_asks"] for r in records), 2) if records else None,
        "model_s_median": round(statistics.median(lat), 3) if lat else None,
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("flights", "success", "by_task", "by_light", "collisions")}), flush=True)


if __name__ == "__main__":
    main()
