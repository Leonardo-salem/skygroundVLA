"""Choose and write D5's episodes (#109) next to the scenario module. Candidates come in seed order (six times the
number needed) and each is set up in a running AirSimNH; a candidate is kept when the drone holds its start, the
target is clearly seen (approach, track: at least VISIBLE of a whole car's pixels) or not seen at all (search) from
there, a driving target moves as planned, and the target shows at least VISIBLE of a whole car from ABOVE metres
straight over its final position, as the inventory requires of parked cars (#119: a car stopping under a tree's
edge could be found but never finished over). The first PER_TASK / 2 kept per task and light are the split's
episodes. Their start frames go on a contact sheet.

    scripts/airsim.sh AirSimNH && PYTHONPATH=. .venv/bin/python scripts/d5_episodes.py --sheet data/sim/d5_starts.png
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from skyground_vla.scenarios import airsim_nh as nh
from skyground_vla.sim import airsim as sim

MARK = 255
ABOVE = 30.0  # metres: the inventory counted each car's pixels from this height (scripts/d5_inventory.py)
VISIBLE = 0.6  # share of a whole car's pixels below which a car counts as hidden, as in the inventory


def visible_pixels(client, episode) -> int:
    """Pixels of the target in the downward camera, from its segmentation ID alone."""
    name = nh.target_name(client, episode)
    client.simSetSegmentationObjectID(".*", 0, True)
    client.simSetSegmentationObjectID(name, MARK, False)
    time.sleep(0.2)
    ids = np.asarray(sim.frames(client, ("tir",))["tir"])[:, :, 0]
    sim.set_heat(client)
    if episode["target"]["kind"] == "spawned":
        client.simSetSegmentationObjectID(name, nh.HEAT, False)
    return int((ids == MARK).sum())


def _hover_over(client, x: float, y: float, z: float) -> None:
    """Move the flying drone to (x, y, z) and hold it there (a teleport can be undone: check a second later)."""
    import airsim

    for _ in range(5):
        client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0, 0, 0)), True)
        client.moveToPositionAsync(x, y, z, 2).join()
        client.hoverAsync().join()
        time.sleep(1.0)
        p = client.getMultirotorState().kinematics_estimated.position
        if math.dist((p.x_val, p.y_val, p.z_val), (x, y, z)) < 2.0:
            return
    raise RuntimeError(f"drone did not reach {x:.1f} {y:.1f} {z:.1f}")


def pixels_from_above(client, episode) -> int:
    """Target pixels seen from ABOVE metres straight over its final position (a driving target's stop)."""
    x, y, z = nh.target_position(episode, 1e6)
    nh.move_target(client, episode, 1e6)
    _hover_over(client, x, y, z - ABOVE)
    time.sleep(0.5)
    return visible_pixels(client, episode)


def main():
    p = argparse.ArgumentParser(description="Write and check D5's episodes.")
    p.add_argument("--sheet", help="contact sheet of every start frame")
    args = p.parse_args()
    inventory = nh.load_inventory()
    whole = float(np.median([c["pixels"] for c in inventory["cars"]]))  # a typical unhidden car from ABOVE metres
    client = sim.connect()
    tiles, problems = [], []
    for split in ("val", "test"):
        need = nh.PER_TASK[split] // 2 + nh.PER_TASK[split] % 2
        kept, counts = [], {}
        for e in nh.episodes(inventory, split, per_task=6 * nh.PER_TASK[split]):
            key = (e["task"], e["light"])
            if counts.get(key, 0) >= (need if e["light"] == "day" else nh.PER_TASK[split] - need):
                continue
            try:
                nh.setup(client, e)
            except RuntimeError as err:
                problems.append((e["id"], str(err)))
                continue
            time.sleep(0.5)
            seen = visible_pixels(client, e)
            clear = seen >= VISIBLE * whole * (ABOVE / e["height"]) ** 2
            if (e["task"] in ("approach", "track") and not clear) or (e["task"].startswith("search") and seen):
                problems.append((e["id"], f"seen {seen} px from the start"))
                continue
            if "drive" in e["target"]:
                before = client.simGetObjectPose(nh.TARGET).position
                nh.move_target(client, e, 5.0)
                time.sleep(0.2)
                after = client.simGetObjectPose(nh.TARGET).position
                moved = math.hypot(after.x_val - before.x_val, after.y_val - before.y_val)
                expected = math.dist(nh.target_position(e, 0)[:2], nh.target_position(e, 5.0)[:2])
                nh.move_target(client, e, 0.0)
                if abs(moved - expected) > 0.5:
                    problems.append((e["id"], f"moved {moved:.1f} m, expected {expected:.1f}"))
                    continue
            tile = None
            if args.sheet:
                rgb = sim.frames(client, ("rgb",))["rgb"]
                if e["light"] == "low":
                    rgb = nh.low_light(rgb)
                tile = rgb.resize((240, 192))
                ImageDraw.Draw(tile).text((4, 4), f"{e['id']}\n{e['expr']}", fill=(255, 255, 0))
            try:
                above = pixels_from_above(client, e)
            except RuntimeError as err:
                problems.append((e["id"], str(err)))
                continue
            if above < VISIBLE * whole:
                problems.append((e["id"], f"{above} px from above"))
                continue
            kept.append(e)
            counts[key] = counts.get(key, 0) + 1
            print(f"{e['id']:22s} {e['light']:4s} {e['expr']:26s} seen {seen:5d} px, from above {above:5d}", flush=True)
            if tile:
                tiles.append(tile)
        kept.sort(key=lambda e: (nh.TASKS.index(e["task"]), e["id"]))
        assert len(kept) == 4 * nh.PER_TASK[split], f"{split}: only {len(kept)} episodes passed"
        with open(os.path.join(os.path.dirname(nh.__file__), f"airsim_nh_{split}.jsonl"), "w") as f:
            f.writelines(json.dumps(e) + "\n" for e in kept)
    print("problems:", problems or "none", flush=True)
    if args.sheet:
        cols = 10
        sheet = Image.new("RGB", (cols * 240, math.ceil(len(tiles) / cols) * 192))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 240, (i // cols) * 192))
        sheet.save(args.sheet, quality=80)


if __name__ == "__main__":
    main()
