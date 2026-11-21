"""D5's scenario suite in AirSimNH (#109), after DroneCATS's four tasks: approach (the target is in view at the
start), search (out of view), track (the target drives along a street, then stops) and search + track. One target
per episode. Success: the drone ends within SUCCESS_M of the target's centre, having declared "finished", before
TIME_LIMIT_S, without a collision.

Targets are parked cars with a clear-cut colour (scripts/d5_inventory.py), named by colour and, when another car in
the start view could carry the same name, by their extreme in that view; or a car spawned from the world's own model
and painted a colour no parked car has, parked by a street or driving along one. The start view is the downward
camera at START_HEIGHT with the drone facing north: image up is north, image right is east, 90 degrees across.
Positions are AirSim's NED metres (x north, y east). Val and test take their start points and targets from different
parts of the map: val west of y = SPLIT_Y, test east of it. D6's training episodes (split "train", #124) come from
the west, as val's, from a different random stream and without val's parked targets; a drone searching there can
still see across the line.
"""

import json
import math
import os
import random
import time

from skyground_vla.scenarios import colours

TASKS = ("approach", "search", "track", "search_track")
LIGHTS = ("day", "low")
PAINTS = ("yellow", "green", "orange")
START_HEIGHT = 40.0
HALF_VIEW = (START_HEIGHT * 512 / 640, START_HEIGHT)  # metres north-south, east-west seen from the start
SUCCESS_M = 5.0
TIME_LIMIT_S = 120.0
LANE = 3.0  # metres from a street's centre line to a spawned car
GAP = 6.0  # metres between a spawned car and any parked car
MARGIN = 3.0  # metres by which an extreme must beat the next car of the same name
SPLIT_Y = -64.0
EDGE = 125.0  # start points stay within +-EDGE metres of the map centre
PER_TASK = {"val": 5, "test": 20}
INVENTORY = os.path.join(os.path.dirname(__file__), "airsim_nh_cars.json")
EXTREMES = {  # word: (axis, sign) in NED; image up is north (+x), image right is east (+y)
    "topmost": (0, 1),
    "bottommost": (0, -1),
    "rightmost": (1, 1),
    "leftmost": (1, -1),
}


def load_inventory(path: str = INVENTORY) -> dict:
    return json.load(open(path))


def in_split(y: float, split: str) -> bool:
    """Whether an east coordinate belongs to the split's part of the map: test east of SPLIT_Y, val and train west."""
    return y >= SPLIT_Y if split == "test" else y < SPLIT_Y


def in_view(start: tuple, point: tuple, margin: float = 0.0) -> bool:
    """Whether a ground point is inside the start view (shrunk by margin metres)."""
    return abs(point[0] - start[0]) <= HALF_VIEW[0] - margin and abs(point[1] - start[1]) <= HALF_VIEW[1] - margin


def names(car: dict) -> set:
    """The colour words a person could use for a parked car: its clear-cut colour, or its loose one."""
    clear = colours.clear(car) if car.get("strong") is not None else None
    return {clear} if clear else ({car["colour"]} if car.get("colour") else set())


def expression(target: dict, start: tuple, cars: list) -> str | None:
    """A sentence naming exactly one parked car from the start view, or None: its colour, plus its extreme in the
    view when another car in view could carry the same colour word."""
    colour = colours.clear(target)
    if colour is None or not in_view(start, (target["x"], target["y"])):
        return None
    rivals = [
        c for c in cars if c["name"] != target["name"] and in_view(start, (c["x"], c["y"])) and colour in names(c)
    ]
    if not rivals:
        return f"the {colour} car"
    for word, (axis, sign) in EXTREMES.items():
        mine = sign * (target["x"], target["y"])[axis]
        if all(mine - sign * (c["x"], c["y"])[axis] >= MARGIN for c in rivals):
            return f"the {word} {colour} car"
    return None


def success(drone: tuple, target: tuple, finished: bool, collided: bool, seconds: float) -> bool:
    """The episode's verdict from the final drone and target centres (NED metres)."""
    return finished and not collided and seconds <= TIME_LIMIT_S and math.dist(drone, target) <= SUCCESS_M


def _street_point(rng, streets, split, cars):
    """A point by a street (LANE off its centre line) in the split, clear of parked cars, and the street's heading."""
    for _ in range(1000):
        s = rng.choice(streets)
        t = rng.uniform(s["from"] + 10, s["to"] - 10)
        side = rng.choice((-1, 1))
        if s["runs"] == "east-west":
            x, y, heading = s["at"] + side * LANE, t, 90.0
        else:
            x, y, heading = t, s["at"] + side * LANE, 0.0
        if in_split(y, split) and all(math.hypot(x - c["x"], y - c["y"]) >= GAP for c in cars):
            # ground height of the nearest parked car: the terrain is not flat
            z = min(cars, key=lambda c: math.hypot(x - c["x"], y - c["y"]))["z"]
            return {"x": x, "y": y, "z": z, "street": s, "heading": heading}
    raise RuntimeError("no free street point")


def _drive(rng, point, split):
    """A straight drive along the point's street at 3-5 m/s for 20-40 s, kept inside the street and the split."""
    s, speed = point["street"], rng.uniform(3.0, 5.0)
    length = speed * rng.uniform(20.0, 40.0)
    along = point["y"] if s["runs"] == "east-west" else point["x"]
    direction = rng.choice((-1, 1))
    end = min(max(along + direction * length, s["from"] + 5), s["to"] - 5)
    if s["runs"] == "east-west":
        if not in_split(end, split):
            end = SPLIT_Y + 5 if split == "test" else SPLIT_Y - 5
        stop = (point["x"], end)
    else:
        stop = (end, point["y"])
    heading = point["heading"] if (end - along) >= 0 else (point["heading"] + 180) % 360
    return {"speed": round(speed, 2), "stop": [round(v, 2) for v in stop], "heading": heading}


def _out_of_view_start(rng, target, split, near, far):
    """A start point near..far metres from the target with the target outside the start view (5 m margin)."""
    for _ in range(1000):
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(near, far)
        start = (target["x"] + d * math.cos(a), target["y"] + d * math.sin(a))
        inside_map = abs(start[0]) <= EDGE and abs(start[1]) <= EDGE
        if inside_map and in_split(start[1], split) and not in_view(start, (target["x"], target["y"]), margin=-5.0):
            return start
    raise RuntimeError("no start point")


def episodes(
    inventory: dict, split: str, seed: int = 0, per_task: int | None = None, exclude: tuple[str, ...] = ()
) -> list[dict]:
    """Candidate episodes of a split in seed order, per_task (default PER_TASK[split]) per task, lights alternating,
    approach half on parked cars other than `exclude`. scripts/d5_episodes.py keeps the first that pass in the
    simulator."""
    rng = random.Random(f"{split}-{seed}")
    cars = [c for c in inventory["cars"]]
    parked = [
        c
        for c in cars
        if c.get("visible") and colours.clear(c) and in_split(c["y"], split) and c["name"] not in exclude
    ]
    out = []
    for task in TASKS:
        for i in range(per_task or PER_TASK[split]):
            light, paint = LIGHTS[i % 2], PAINTS[(i + TASKS.index(task)) % len(PAINTS)]
            ep = {"id": f"{split}-{task}-{i:02d}", "split": split, "task": task, "light": light, "height": START_HEIGHT}
            if task == "approach" and i % 2 == 0:
                for _ in range(1000):
                    target = rng.choice(parked)
                    start = (
                        target["x"] + rng.uniform(-0.5, 0.5) * HALF_VIEW[0],
                        target["y"] + rng.uniform(-0.5, 0.5) * HALF_VIEW[1],
                    )
                    expr = expression(target, start, cars)
                    if expr and in_split(start[1], split):
                        break
                ep["target"] = {
                    "kind": "parked",
                    "name": target["name"],
                    "colour": colours.clear(target),
                    "x": target["x"],
                    "y": target["y"],
                    "z": target["z"],
                }
            else:
                point = _street_point(rng, inventory["streets"], split, cars)
                if task in ("approach", "track"):
                    start = (point["x"] + rng.uniform(-10, 10), point["y"] + rng.uniform(-10, 10))
                    start = (min(max(start[0], -EDGE), EDGE), min(max(start[1], -EDGE), EDGE))
                else:
                    start = _out_of_view_start(rng, point, split, 50.0, 90.0)
                expr = f"the {paint} car"
                ep["target"] = {
                    "kind": "spawned",
                    "colour": paint,
                    "x": point["x"],
                    "y": point["y"],
                    "z": point["z"],
                    "heading": point["heading"],
                }
                if task in ("track", "search_track"):
                    ep["target"]["drive"] = _drive(rng, point, split)
            ep["start"] = [round(start[0], 2), round(start[1], 2)]
            ep["expr"] = expr
            verb = "Follow" if task in ("track", "search_track") else "Fly to"
            ep["instruction"] = f"{verb} {expr} and stop right above it."
            out.append(ep)
    return out


def train_candidates(inventory: dict, seed: int, per_task: int) -> list[dict]:
    """D6's training episodes (#124): candidates of the train split in seed order with the tasks interleaved (a run
    stopped early is still balanced), none on val's parked targets and none starting on the test side."""
    val = [json.loads(line) for line in open(os.path.join(os.path.dirname(__file__), "airsim_nh_val.jsonl"))]
    exclude = tuple(sorted({e["target"]["name"] for e in val if e["target"]["kind"] == "parked"}))
    out = episodes(inventory, "train", seed, per_task=per_task, exclude=exclude)
    # the generator lets approach and track starts stray up to 10 m from a street point: none on the test side
    out = [e for e in out if in_split(e["start"][1], "train")]
    out.sort(key=lambda e: (int(e["id"].rsplit("-", 1)[1]), TASKS.index(e["task"])))
    return out


TARGET = "d5_target"
TEXTURES = os.path.join(os.path.dirname(__file__), "textures")
HEAT = 215  # the target is a car: hottest in the synthetic thermal view, as the parked cars (#99)


def low_light(image, seed: int = 0):
    """Simulated low light for an RGB frame: darkened with a gamma curve and given sensor noise. AirSimNH ignores
    AirSim's time of day (#109), so D5's night is this, and is labelled "simulated low light" wherever it is used."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    v = np.asarray(image, dtype=float) / 255.0
    dark = 255.0 * 0.22 * v**1.5 + rng.normal(0.0, 4.0, v.shape)
    return Image.fromarray(np.clip(dark, 0, 255).astype(np.uint8))


def target_position(episode: dict, seconds: float) -> tuple:
    """Where the episode's target is after `seconds` (NED metres): a driving target moves along its street at its
    speed until it reaches its stop."""
    t = episode["target"]
    start = (t["x"], t["y"])
    if "drive" not in t:
        return (start[0], start[1], t["z"])
    stop = t["drive"]["stop"]
    length = math.dist(start, stop)
    f = min(1.0, t["drive"]["speed"] * seconds / length) if length else 1.0
    return (start[0] + f * (stop[0] - start[0]), start[1] + f * (stop[1] - start[1]), t["z"])


def setup(client, episode: dict) -> None:
    """Put the simulator in the episode's start state: earlier targets removed, the target placed (a parked car
    stays; a spawned one is placed and painted), the synthetic heat set, and the drone hovering at the start."""
    import airsim

    from skyground_vla.sim import airsim as sim

    for name in client.simListSceneObjects():
        if name.startswith(TARGET):
            client.simDestroyObject(name)
    client.reset()
    client.enableApiControl(True)
    client.armDisarm(True)
    sim.set_heat(client)
    t = episode["target"]
    if t["kind"] == "spawned":
        pose = airsim.Pose(
            airsim.Vector3r(t["x"], t["y"], t["z"]), airsim.to_quaternion(0, 0, math.radians(t["heading"]))
        )
        name = client.simSpawnObject(TARGET, "Car_01", pose, airsim.Vector3r(1, 1, 1), False)
        client.simSetObjectMaterialFromTexture(name, os.path.join(TEXTURES, f"{t['colour']}.png"))
        client.simSetSegmentationObjectID(name, HEAT, False)
    # a landed drone ignores a teleport: take off first, then jump to the start and hold there; check, and retry.
    # A teleport can still be undone (the drone drifts back to where it was): the next retries climb to the start's
    # height and fly there level (a straight climbing line from near the ground ran into trees), and the last ones
    # reset the drone and start over.
    x, y = episode["start"]
    z = t["z"] - episode["height"]
    for attempt in range(5):
        if attempt in (0, 3, 4):
            if attempt:
                client.reset()
                client.enableApiControl(True)
                client.armDisarm(True)
            client.takeoffAsync().join()
            client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0, 0, 0)), True)
            client.moveToPositionAsync(x, y, z, 2).join()
        else:  # flying already: take-off again would climb
            client.moveToZAsync(z, 3).join()
            client.moveToPositionAsync(x, y, z, 5).join()
        client.hoverAsync().join()
        time.sleep(1.0 if attempt == 0 else 2.0)  # still there a second later: a teleport can be undone
        p = client.getMultirotorState().kinematics_estimated.position
        if math.dist((p.x_val, p.y_val, p.z_val), (x, y, z)) < 2.0:
            return
    raise RuntimeError(
        f"drone did not reach the start of {episode['id']}: at {p.x_val:.1f} {p.y_val:.1f} {p.z_val:.1f}, "
        f"not {x:.1f} {y:.1f} {z:.1f}"
    )


def move_target(client, episode: dict, seconds: float) -> None:
    """Place a driving target where it is after `seconds`."""
    import airsim

    if "drive" not in episode["target"]:
        return
    x, y, z = target_position(episode, seconds)
    t = episode["target"]
    heading = t["drive"]["heading"]
    client.simSetObjectPose(
        TARGET, airsim.Pose(airsim.Vector3r(x, y, z), airsim.to_quaternion(0, 0, math.radians(heading))), True
    )


MARK = 255


def target_mask(client, episode: dict):
    """The target's pixels in the downward camera now, as a boolean array, from its segmentation ID alone; the
    synthetic heat is restored after."""
    import numpy as np

    from skyground_vla.sim import airsim as sim

    name = target_name(client, episode)
    client.simSetSegmentationObjectID(".*", 0, True)
    client.simSetSegmentationObjectID(name, MARK, False)
    time.sleep(0.15)
    ids = np.asarray(sim.frames(client, ("tir",))["tir"])[:, :, 0]
    sim.set_heat(client)
    if episode["target"]["kind"] == "spawned":
        client.simSetSegmentationObjectID(name, HEAT, False)
    return ids == MARK


def target_name(client, episode: dict) -> str:
    """The simulator's object name of the episode's target."""
    return episode["target"]["name"] if episode["target"]["kind"] == "parked" else TARGET


IMAGE_EXTREMES = {  # word: (box coordinate, sign) in image pixels: smaller y is higher
    "topmost": (1, -1),
    "bottommost": (1, 1),
    "leftmost": (0, -1),
    "rightmost": (0, 1),
}


def image_expression(colour: str, target_box: list, rivals: list[list], margin_px: float) -> str | None:
    """A sentence naming the target by colour in a frame, with its extreme when other boxes in the frame could carry
    the same colour word (rivals); None when no extreme beats every rival by margin_px."""
    if not rivals:
        return f"the {colour} car"

    def centre(b):
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

    for word, (axis, sign) in IMAGE_EXTREMES.items():
        mine = sign * centre(target_box)[axis]
        if all(mine - sign * centre(r)[axis] >= margin_px for r in rivals):
            return f"the {word} {colour} car"
    return None
