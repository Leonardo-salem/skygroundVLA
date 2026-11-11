"""D4a's pass test (#100): a scripted flight over AirSimNH, headless, with the D3 grounding model in the loop, recorded.

Phase 1, without the model: the simulator runs freely while RGB + synthetic thermal pairs are captured, to measure
whether it keeps real time. Phase 2: the drone flies north at a fixed height and speed with the simulator running
freely; a frame pair is captured every 1 / --fps simulated seconds for the video, and once per simulated second the
simulator is paused while the model answers on the current frames (the rule fixed in #100). The synthetic thermal
camera draws every car at one grey level, so each car's box is known: DVRef's generator writes a single-target
sentence about them as for M3OT (#73), and the answer is scored as a lock (#77). Those scores are exploratory; the
pass is about the loop.

    python scripts/d4_flight.py --adapter runs/d3_lora_rgbt/step-106 --sensors rgb tir --out runs/d4_flight/rgbt
"""

import argparse
import json
import os
import random
import statistics
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from skyground_vla import inference
from skyground_vla.data import dvref, m3ot
from skyground_vla.metrics.selective import confidence
from skyground_vla.metrics.tracking import lock
from skyground_vla.sim import airsim as sim

CAR = 236  # grey level of heat 215 (cars) in AirSim's infrared view
MIN_AREA = 30  # px; smaller blobs are cars almost hidden by trees
HOLD = 5  # steps an answer stays drawn after the frame it was given for


def vehicle_boxes(tir: Image.Image) -> list[list[float]]:
    """Boxes of the cars in a synthetic thermal frame: connected blobs at the car level, after closing small gaps."""
    mask = (np.asarray(tir)[:, :, 0] == CAR).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [[float(x), float(y), float(x + w), float(y + h)] for x, y, w, h, a in stats[1:n] if a >= MIN_AREA]


def query(boxes: list[list[float]], width: int, height: int, rng: random.Random) -> tuple[str, str, list] | None:
    """One single-target sentence about the cars, as M3OT's queries are made (target clear of the image border)."""
    cands = dvref.candidates([{"class": "vehicle", "box": b} for b in boxes], width, height, m3ot.VEHICLE)
    single = {
        k: [(e, tg) for e, tg in cands[k] if len(tg) == 1 and not _at_border(tg[0], width, height)] for k in m3ot.SINGLE
    }
    kinds = [k for k in m3ot.SINGLE if single[k]]
    if not kinds:
        return None
    kind = rng.choice(kinds)
    expr, targets = rng.choice(single[kind])
    return kind, expr, targets[0]


def _at_border(box, width, height, margin=1):
    return box[0] <= margin or box[1] <= margin or box[2] >= width - margin or box[3] >= height - margin


def free_run(client, seconds: float) -> dict:
    """Capture RGB + synthetic thermal pairs while the simulator runs freely: pairs per second and sim clock speed."""
    t0, s0, n = time.perf_counter(), sim.pose(client)["t"], 0
    while time.perf_counter() - t0 < seconds:
        sim.frames(client)
        n += 1
    wall, simulated = time.perf_counter() - t0, sim.pose(client)["t"] - s0
    return {"pairs_per_s": round(n / wall, 1), "sim_s_per_wall_s": round(simulated / wall, 3)}


def overlay(rgb, tir, header, boxes):
    """RGB | synthetic thermal side by side under a header, with (box, colour) outlines on both."""
    w, h = rgb.size
    frame = Image.new("RGB", (2 * w + 8, h + 66), "black")
    for i, im in enumerate((rgb, tir)):
        im = im.copy()
        draw = ImageDraw.Draw(im)
        for box, colour in boxes:
            draw.rectangle(box, outline=colour, width=2)
        frame.paste(im, (i * (w + 8), 66))
    draw, font = ImageDraw.Draw(frame), ImageFont.load_default(size=15)
    for i, line in enumerate(header):
        draw.text((6, 4 + 20 * i), line, fill="white" if i < 2 else "#bbbbbb", font=font)
    return frame


def main():
    p = argparse.ArgumentParser(description="Scripted AirSim flight with the grounding model in the loop (#100).")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--sensors", nargs="+", default=["rgb", "tir"])
    p.add_argument("--height", type=float, default=60.0, help="metres above the start point")
    p.add_argument("--speed", type=float, default=3.0, help="m/s, north")
    p.add_argument("--seconds", type=int, default=60, help="simulated seconds of flight")
    p.add_argument("--fps", type=int, default=10, help="recorded frame pairs per simulated second")
    p.add_argument("--free-run", type=float, default=10.0, help="wall seconds of phase 1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)

    model = inference.load_model(args.model, args.adapter)
    processor = inference.load_processor(args.model)
    client = sim.connect()
    client.reset()
    client.enableApiControl(True)
    client.armDisarm(True)
    sim.set_heat(client)
    sim.take_off(client, args.height)
    phase1 = free_run(client, args.free_run)

    rng = random.Random(args.seed)
    warm = os.path.join(args.out, "frames", "warmup.png")
    sim.frames(client)["rgb"].save(warm)
    inference.predict(
        model,
        processor,
        [{"sensors": {s: warm for s in args.sensors}, "expr": "the vehicle"}],
        1,
        64,
        "plain",
        sensors=tuple(args.sensors),
    )
    client.moveByVelocityZAsync(args.speed, 0, -args.height, args.seconds + 10)
    video = None
    rows, shown, model_wall = [], None, 0.0
    start, wall0 = sim.pose(client)["t"], time.perf_counter()
    for k in range(args.seconds * args.fps):
        while sim.pose(client)["t"] - start < k / args.fps:
            time.sleep(0.002)
        frames = sim.frames(client)
        pose = sim.pose(client)
        row = {
            "step": k,
            **{key: round(v, 3) for key, v in pose.items()},
            "late_s": round(pose["t"] - start - k / args.fps, 3),
        }
        if k % args.fps == 0:
            boxes = vehicle_boxes(frames["tir"])
            row["vehicles"] = len(boxes)
            q = query(boxes, *frames["rgb"].size, rng)
            if q:
                kind, expr, target = q
                client.simPause(True)
                t0 = time.perf_counter()
                paths = {}
                for s in args.sensors:
                    paths[s] = os.path.join(args.out, "frames", f"{k:04d}_{s}.png")
                    frames[s].save(paths[s])
                (ans,) = inference.predict(
                    model, processor, [{"sensors": paths, "expr": expr}], 1, 64, "plain", sensors=tuple(args.sensors)
                )
                latency = time.perf_counter() - t0
                client.simPause(False)
                model_wall += latency
                result = lock(ans["pred"], target)
                row["query"] = {
                    "type": kind,
                    "expr": expr,
                    "target": target,
                    "raw": ans["raw"],
                    "pred": ans["pred"],
                    "conf_mean": round(confidence(ans["token_logprobs"], "mean"), 4),
                    "conf_min": round(confidence(ans["token_logprobs"], "min"), 4),
                    "lock": result,
                    "latency_s": round(latency, 3),
                }
                shown = (k, row["query"])
        boxes, header = (
            [],
            [f"t = {k / args.fps:.1f} s   height {pose['height']:.0f} m   synthetic thermal on the right"],
        )
        if shown and k - shown[0] < HOLD:
            q = shown[1]
            boxes.append((q["target"], "white"))
            if q["pred"]:
                boxes += [(b, "lime" if q["lock"] == "right" else "red") for b in q["pred"]]
            header = [
                f'"{q["expr"]}"   answer at t = {shown[0] / args.fps:.1f} s',
                f"{q['lock']} lock, confidence {q['conf_mean']:.3f}, model {1000 * q['latency_s']:.0f} ms (sim paused)",
                header[0] + "   white: true box",
            ]
        image = overlay(frames["rgb"], frames["tir"], header, boxes)
        if video is None:
            video = cv2.VideoWriter(
                os.path.join(args.out, "flight.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, image.size
            )
        video.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        rows.append(row)
    wall = time.perf_counter() - wall0
    simulated = sim.pose(client)["t"] - start
    video.release()
    client.reset()

    with open(os.path.join(args.out, "steps.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    queries = [r["query"] for r in rows if "query" in r]
    latency = sorted(q["latency_s"] for q in queries)
    metrics = {
        **vars(args),
        "free_run": phase1,
        "flight": {
            "sim_s": round(simulated, 2),
            "wall_s": round(wall, 1),
            "model_wall_s": round(model_wall, 1),
            "sim_s_per_wall_s": round(simulated / wall, 3),
            "sim_s_per_wall_s_without_model": round(simulated / (wall - model_wall), 3),
            "frames_late_by_median_ms": round(1000 * statistics.median(r["late_s"] for r in rows), 1),
            "frames_late_by_max_ms": round(1000 * max(r["late_s"] for r in rows), 1),
        },
        "model_ms": {
            "median": round(1000 * statistics.median(latency), 1),
            "p90": round(1000 * latency[int(0.9 * (len(latency) - 1))], 1),
        }
        if latency
        else None,
        "queries": len(queries),
        "right_lock": round(100 * sum(q["lock"] == "right" for q in queries) / len(queries), 2) if queries else None,
        "vehicles_per_query_frame": round(statistics.mean(r["vehicles"] for r in rows if "vehicles" in r), 1),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps({k: metrics[k] for k in ("free_run", "flight", "model_ms", "queries", "right_lock")}))


if __name__ == "__main__":
    main()
