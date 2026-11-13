"""Inventory of AirSimNH's parked cars for D5's scenario suite (#109): pose, heading and colour of each, written once
to JSON. The drone is placed 30 m above each car in turn (teleported; the simulator ignores that while paused); only
that car carries a segmentation ID, so its pixels are found in the ID view and its colour is read from the RGB pixels
under them.

    scripts/airsim.sh AirSimNH && PYTHONPATH=. .venv/bin/python scripts/d5_inventory.py --out data/sim/airsim_nh_cars.json
"""

import argparse
import json
import math
import re
import time

import airsim
import numpy as np
from PIL import Image

from skyground_vla.scenarios import colours
from skyground_vla.sim import airsim as sim

ABOVE = 30.0  # metres above the car
MARK = 255
VISIBLE = 0.6  # share of the typical car's pixels below which a car counts as hidden


def main():
    p = argparse.ArgumentParser(description="Inventory AirSimNH's parked cars.")
    p.add_argument("--out", required=True)
    p.add_argument("--sheet", help="optional contact sheet of the car crops, to check the colours by eye")
    args = p.parse_args()
    client = sim.connect()
    client.reset()
    names = sorted(n for n in client.simListSceneObjects() if re.fullmatch(r"Car_\d+(_\d+)?", n))  # not Car_Porch_*
    client.simSetSegmentationObjectID(".*", 0, True)
    cars, crops = [], []
    for name in names:
        pose = client.simGetObjectPose(name)
        x, y, z = pose.position.x_val, pose.position.y_val, pose.position.z_val
        q = pose.orientation
        yaw = sim.yaw(q.w_val, q.x_val, q.y_val, q.z_val)
        client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, z - ABOVE), airsim.to_quaternion(0, 0, 0)), True)
        client.simSetSegmentationObjectID(name, MARK, False)
        time.sleep(0.3)
        frames = sim.frames(client, ("rgb", "tir"))
        client.simSetSegmentationObjectID(name, 0, False)
        ids = np.asarray(frames["tir"])[:, :, 0]
        background = np.bincount(ids.ravel()).argmax()
        mask = ids != background
        rgb = np.asarray(frames["rgb"])
        visible = int(mask.sum())
        colour = colours.name(rgb[mask]) if visible >= 30 else None
        feats = (
            {k: (round(v, 3) if v is not None else None) for k, v in colours.features(rgb[mask]).items()}
            if visible >= 30
            else {}
        )
        cars.append(
            {"name": name, "x": x, "y": y, "z": z, "yaw": round(yaw, 1), "colour": colour, "pixels": visible, **feats}
        )
        if args.sheet and visible:
            ys, xs = np.nonzero(mask)
            c = Image.fromarray(rgb).crop((xs.min() - 8, ys.min() - 8, xs.max() + 8, ys.max() + 8)).resize((96, 96))
            crops.append((c, f"{name} {colour}"))
    client.reset()
    # a car mostly under a tree shows far fewer pixels than the typical car at the same height: not a usable target
    typical = float(np.median([c["pixels"] for c in cars]))
    for c in cars:
        c["visible"] = c["pixels"] >= VISIBLE * typical
    # streets: rows of 16 m road tiles sharing an x (north coordinate: the street runs east-west) or a y (runs north-south)
    tiles = [client.simGetObjectPose(n).position for n in client.simListSceneObjects() if re.fullmatch(r"Road_\d+", n)]
    streets = []
    for axis, other in (("x", "y"), ("y", "x")):
        rows = {}
        for t in tiles:
            rows.setdefault(round(getattr(t, f"{axis}_val")), []).append(getattr(t, f"{other}_val"))
        for at, along in rows.items():
            if len(along) >= 8:
                streets.append(
                    {
                        "runs": "east-west" if axis == "x" else "north-south",
                        "at": at,
                        "from": min(along),
                        "to": max(along),
                    }
                )
    with open(args.out, "w") as f:
        json.dump({"world": "AirSimNH", "cars": cars, "streets": streets}, f, indent=1)
    print(f"{len(streets)} streets", streets, flush=True)
    print(f"{len(cars)} cars, colours {sorted({c['colour'] for c in cars}, key=str)}", flush=True)
    if args.sheet:
        from PIL import ImageDraw

        cols = 10
        sheet = Image.new("RGB", (cols * 100, math.ceil(len(crops) / cols) * 112), "white")
        for i, (c, label) in enumerate(crops):
            sheet.paste(c, ((i % cols) * 100, (i // cols) * 112))
            ImageDraw.Draw(sheet).text(((i % cols) * 100, (i // cols) * 112 + 97), label, fill="black")
        sheet.save(args.sheet)


if __name__ == "__main__":
    main()
