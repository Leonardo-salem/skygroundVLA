"""D5's grounding probe set (#110): frames from AirSimNH with one sentence each, in the repository's sample schema
(skyground_vla/data/d5probe.py loads them), to choose the grounding model the agent uses.

Each frame: the camera at a random point of the split's area, 20-60 m up, level, facing north; up to two cars spawned by
nearby streets and painted (yellow, green, orange). The sentence names either a painted car ("the yellow car") or a
parked car with a clear-cut colour ("the red car", or its extreme in the frame when another car in view could carry
the same colour word). Every candidate object's visible box comes from its own segmentation mask, one object at a
time, so occlusion counts. Odd frames are simulated low light (scenarios.airsim_nh.low_light); the synthetic thermal
frame is saved for every frame. A car showing less than VISIBLE of a whole car's pixels (mostly under leaves or a
roof: the ID view draws the bits seen between leaves, whose box spans the whole car) is never the target, but still
counts as a rival when the sentence must single the target out.

The world runs without a drone (ComputerVision mode): a hovering drone that is teleported flies back towards its old
set point, tilting by up to 25 degrees, so its frames and masks disagree; the bare camera sits exactly where it is put.

With --empty the frames have no target (written to <split>_empty): the sentence names a paint colour that no car in
view carries (parked cars never do), and the right answer is "none". The operator threshold counts them, as D3's did.

    scripts/airsim.sh AirSimNH cv && PYTHONPATH=. .venv/bin/python scripts/d5_probe.py --split val --n 200
    PYTHONPATH=. .venv/bin/python scripts/d5_probe.py --split val --n 100 --empty
"""

import argparse
import json
import math
import os
import random
import time

import airsim
import numpy as np

from skyground_vla.data import ROOT
from skyground_vla.scenarios import airsim_nh as nh
from skyground_vla.scenarios import colours
from skyground_vla.sim import airsim as sim

MARK = 255
MIN_PIXELS = 30
VISIBLE = 0.6  # as in scripts/d5_inventory.py: share of a whole car's pixels below which a car counts as hidden
INVENTORY_ABOVE = 30.0  # m: the inventory counted each car's pixels from this height
AREA = {"val": ((-120.0, 120.0), (-125.0, -70.0))}  # x (north) and y (east) ranges; train / test areas stay unused


def mask_box(client, name):
    """The object's visible box in the downward camera (pixels) and its pixel count, from its own segmentation ID;
    None if unseen."""
    client.simSetSegmentationObjectID(".*", 0, True)
    client.simSetSegmentationObjectID(name, MARK, False)
    time.sleep(0.15)
    ids = np.asarray(sim.frames(client, ("tir",))["tir"])[:, :, 0]
    ys, xs = np.nonzero(ids == MARK)
    if len(xs) < MIN_PIXELS:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], len(xs)


def _target(seen, rng, px_per_m):
    """(car, sentence) for a frame: a painted car when one is in view (half the time), else a parked car with a clear
    colour; never a hidden car or one at the frame's edge. None if no car in view can be singled out."""
    options = [
        o
        for o in seen
        if o["colour"]
        and not o["hidden"]
        and (o["kind"] == "painted")
        == (rng.random() < 0.5 or not any(s["kind"] == "parked" and s["colour"] and not s["hidden"] for s in seen))
    ]
    rng.shuffle(options)
    for o in options:
        rivals = [s["box"] for s in seen if s is not o and o["colour"] in s["names"]]
        expr = nh.image_expression(o["colour"], o["box"], rivals, 3.0 * px_per_m)
        border = o["box"][0] <= 1 or o["box"][1] <= 1 or o["box"][2] >= 639 or o["box"][3] >= 511
        if expr and not border:
            return o, expr
    return None


def main():
    p = argparse.ArgumentParser(description="Generate D5's grounding probe frames.")
    p.add_argument("--split", default="val", choices=sorted(AREA))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--empty", action="store_true", help="frames without the target")
    args = p.parse_args()
    part = args.split + ("_empty" if args.empty else "")
    out = os.path.join(ROOT, "sim", "d5_probe", part)
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    inventory = nh.load_inventory()
    cars = inventory["cars"]
    whole = float(np.median([c["pixels"] for c in cars]))  # a typical unhidden car, INVENTORY_ABOVE over it
    rng = random.Random(f"probe-{part}-{args.seed}")
    client = sim.connect(fly=False)
    for name in client.simListSceneObjects():
        if name.startswith(nh.TARGET):
            client.simDestroyObject(name)
    sim.set_heat(client)
    (x0, x1), (y0, y1) = AREA[args.split]
    rows = []
    spawned = 0  # Unreal frees a destroyed actor's name only later: every spawn gets a new one
    while len(rows) < args.n:
        i = len(rows)
        h = rng.uniform(20.0, 60.0)
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        half = (h * 512 / 640, h)
        ground = min(cars, key=lambda c: math.hypot(cx - c["x"], cy - c["y"]))["z"]
        # painted cars by streets in view
        painted = []
        for colour in rng.sample(nh.PAINTS, rng.choice((0, 1, 2))):
            for _ in range(200):
                s = rng.choice(inventory["streets"])
                t = rng.uniform(s["from"] + 5, s["to"] - 5)
                side = rng.choice((-1, 1))
                px, py = (s["at"] + side * nh.LANE, t) if s["runs"] == "east-west" else (t, s["at"] + side * nh.LANE)
                clear = all(math.hypot(px - c["x"], py - c["y"]) >= nh.GAP for c in cars + painted)
                if abs(px - cx) <= half[0] * 0.8 and abs(py - cy) <= half[1] * 0.8 and clear:
                    painted.append(
                        {"name": f"{nh.TARGET}_{colour}", "x": px, "y": py, "colour": colour, "runs": s["runs"]}
                    )
                    break
        for name in client.simListSceneObjects():
            if name.startswith(nh.TARGET):
                client.simDestroyObject(name)
        client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(cx, cy, ground - h), airsim.to_quaternion(0, 0, 0)), True)
        for c in painted:
            heading = 90.0 if c["runs"] == "east-west" else 0.0
            pose = airsim.Pose(
                airsim.Vector3r(c["x"], c["y"], ground), airsim.to_quaternion(0, 0, math.radians(heading))
            )
            spawned += 1
            name = client.simSpawnObject(f"{c['name']}_{spawned}", "Car_01", pose, airsim.Vector3r(1, 1, 1), False)
            client.simSetObjectMaterialFromTexture(name, os.path.join(nh.TEXTURES, f"{c['colour']}.png"))
            c["name"] = name
        time.sleep(0.5)
        # visible boxes of every car that could be in view
        near = [c for c in cars if abs(c["x"] - cx) <= half[0] + 5 and abs(c["y"] - cy) <= half[1] + 5]
        seen = []
        for c in near:
            found = mask_box(client, c["name"])
            if found:
                seen.append(
                    {
                        "box": found[0],
                        "hidden": found[1] < VISIBLE * whole * (INVENTORY_ABOVE / (h + c["z"] - ground)) ** 2,
                        "names": nh.names(c),
                        "colour": colours.clear(c) if c.get("strong") is not None else None,
                        "kind": "parked",
                    }
                )
        for c in painted:
            found = mask_box(client, c["name"])
            if found:
                seen.append(
                    {
                        "box": found[0],
                        "hidden": found[1] < VISIBLE * whole * (INVENTORY_ABOVE / h) ** 2,
                        "names": {c["colour"]},
                        "colour": c["colour"],
                        "kind": "painted",
                    }
                )
        sim.set_heat(client)
        for c in painted:
            client.simSetSegmentationObjectID(c["name"], nh.HEAT, False)
        time.sleep(0.3)
        frames = sim.frames(client, ("rgb", "tir"))
        if args.empty:
            absent = [c for c in nh.PAINTS if c not in {p["colour"] for p in painted}]
            chosen = ({"box": None, "kind": "none"}, f"the {rng.choice(absent)} car")
        else:
            chosen = _target(seen, rng, 640 / (2 * h))
        if chosen is None:
            continue
        o, expr = chosen
        light = "low" if i % 2 else "day"
        rgb = nh.low_light(frames["rgb"], seed=i) if light == "low" else frames["rgb"]
        paths = {
            "rgb": os.path.join(out, "frames", f"{i:04d}_rgb.png"),
            "tir": os.path.join(out, "frames", f"{i:04d}_tir.png"),
        }
        rgb.save(paths["rgb"])
        frames["tir"].save(paths["tir"])
        rows.append(
            {
                "id": f"{part}/{i:04d}",
                "expr": expr,
                "targets": [o["box"]] if o["box"] else [],
                "kind": o["kind"],
                "light": light,
                "height": round(h, 1),
                "camera": [round(cx, 2), round(cy, 2), round(ground - h, 2)],
                "cars_in_view": len(seen),
                "sensors": {k: os.path.relpath(v, ROOT) for k, v in paths.items()},
            }
        )
        print(f"{i:4d} {light:4s} h {h:4.1f} cars {len(seen):2d}  {expr}", flush=True)
    for name in client.simListSceneObjects():
        if name.startswith(nh.TARGET):
            client.simDestroyObject(name)
    with open(os.path.join(out, "samples.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
