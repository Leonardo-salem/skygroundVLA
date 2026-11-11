"""DVRef: referring expressions generated from DroneVehicle's infrared labels, on aligned RGB-infrared pairs (D2).

Every expression comes with the target set its definition picks out, so it refers to exactly those boxes; wording
never uses colour (there is none at night or in thermal). Types: the only object of a class, all of a class, a class
in an image half or quadrant, an extreme (leftmost, largest, ...), the object closest to a unique landmark, and no
target. Margins keep near-ties out. `scripts/make_dvref.py` writes `OUT/<split>.jsonl`; splits are DroneVehicle's.
"""

import json
import math
import os
import random

from skyground_vla.data import ROOT
from skyground_vla.data import dronevehicle as dv

OUT = os.path.join(ROOT, "dvref")
SPLITS = dv.SPLITS
PER_PAIR = 2
NO_TARGET_SHARE = 0.1
MAX_TARGETS = 12
LINE_MARGIN = 0.05  # of the image side, around a half line
POSITION_MARGIN = 10  # px between the extreme object and the runner-up
AREA_RATIO = 1.25
DISTANCE_RATIO = 1.25

PLURAL = {"car": "cars", "truck": "trucks", "bus": "buses", "van": "vans", "freight car": "freight cars"}
# region: (horizontal half or None, vertical half or None, phrase)
REGIONS = (
    ("left", None, "on the left side"),
    ("right", None, "on the right side"),
    (None, "top", "at the top"),
    (None, "bottom", "at the bottom"),
    ("left", "top", "in the top left"),
    ("right", "top", "in the top right"),
    ("left", "bottom", "in the bottom left"),
    ("right", "bottom", "in the bottom right"),
)


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _size(o):
    """The vehicle's true area when the label has it, else its box's."""
    return o.get("area") or _area(o["box"])


def _at_border(box, w, h):
    return box[0] <= 1 or box[1] <= 1 or box[2] >= w - 1 or box[3] >= h - 1


def _noun(cls, n, plural):
    return cls if n == 1 else plural[cls]


def _in_region(box, h, v, w, hgt):
    """True / False if the box centre is clearly inside / outside the region, None if too close to a line used."""
    x, y = _centre(box)
    for half, value, size in ((h, x, w), (v, y, hgt)):
        if half is None:
            continue
        if abs(value - size / 2) < LINE_MARGIN * size:
            return None
    inside_h = h is None or (x < w / 2) == (h == "left")
    inside_v = v is None or (y < hgt / 2) == (v == "top")
    return inside_h and inside_v


def candidates(
    objects: list[dict], width: int = dv.WIDTH, height: int = dv.HEIGHT, plural: dict[str, str] = PLURAL
) -> dict[str, list[tuple]]:
    """Every valid (expression, target boxes) of one image, by type; `plural` names the classes asked about."""
    by_class, objects_of = {}, {}
    for o in objects:
        by_class.setdefault(o["class"], []).append(o["box"])
        objects_of.setdefault(o["class"], []).append(o)
    out = {"unique": [], "all": [], "region": [], "extreme": [], "relation": [], "none": []}

    for cls in plural:
        boxes = by_class.get(cls, [])
        if not boxes:
            out["none"].append((f"the {cls}", []))
            continue
        if len(boxes) == 1:
            out["unique"].append((f"the {cls}", boxes))
        elif len(boxes) <= MAX_TARGETS:
            out["all"].append((f"all the {plural[cls]}", boxes))
        for h, v, phrase in REGIONS:
            inside = [_in_region(b, h, v, width, height) for b in boxes]
            if None in inside:
                continue
            targets = [b for b, i in zip(boxes, inside, strict=True) if i]
            if not targets:
                out["none"].append((f"the {cls} {phrase}", []))
            elif len(targets) < len(boxes) and len(targets) <= MAX_TARGETS:
                out["region"].append((f"the {_noun(cls, len(targets), plural)} {phrase}", targets))
        if len(boxes) >= 2:
            for name, key, lead in (
                ("leftmost", lambda b: -_centre(b)[0], POSITION_MARGIN),
                ("rightmost", lambda b: _centre(b)[0], POSITION_MARGIN),
                ("topmost", lambda b: -_centre(b)[1], POSITION_MARGIN),
                ("bottommost", lambda b: _centre(b)[1], POSITION_MARGIN),
            ):
                first, second = sorted(boxes, key=key, reverse=True)[:2]
                if key(first) - key(second) >= lead:
                    out["extreme"].append((f"the {name} {cls}", [first]))
            for name, sign in (("largest", 1), ("smallest", -1)):
                first, second = sorted(objects_of[cls], key=lambda o: sign * _size(o), reverse=True)[:2]
                big, small = max(_size(first), _size(second)), min(_size(first), _size(second))
                # a vehicle cut by the image edge cannot be judged by its size
                if _at_border(first["box"], width, height):
                    continue
                if small > 0 and big / small >= AREA_RATIO:
                    out["extreme"].append((f"the {name} {cls}", [first["box"]]))

    for landmark_cls, landmarks in by_class.items():
        if len(landmarks) != 1:
            continue
        lx, ly = _centre(landmarks[0])
        for cls, boxes in by_class.items():
            if cls == landmark_cls or len(boxes) < 2:
                continue
            ranked = sorted(boxes, key=lambda b: math.dist(_centre(b), (lx, ly)))
            d1, d2 = (math.dist(_centre(b), (lx, ly)) for b in ranked[:2])
            if d1 > 0 and d2 / d1 >= DISTANCE_RATIO:
                out["relation"].append((f"the {cls} closest to the {landmark_cls}", ranked[:1]))
    return out


def sample(cands: dict[str, list[tuple]], rng: random.Random) -> list[tuple[str, str, list]]:
    """Up to PER_PAIR expressions of different types, and a no-target one for NO_TARGET_SHARE of the pairs."""
    types = [t for t in cands if t != "none" and cands[t]]
    rng.shuffle(types)
    picked = [(t, *rng.choice(cands[t])) for t in types[:PER_PAIR]]
    if cands["none"] and rng.random() < NO_TARGET_SHARE:
        picked.append(("none", *rng.choice(cands["none"])))
    return picked


def generate(split: str) -> list[dict]:
    """The expressions of one split, seeded by pair so that a pair always gets the same ones."""
    rows = []
    for p in dv.pairs(split):
        if not p["complete"]:
            continue
        rng = random.Random(f"{split}/{p['name']}")
        for k, (kind, expr, targets) in enumerate(sample(candidates(p["objects"]), rng)):
            rows.append(
                {
                    "id": f"{split}/{p['name']}/{k}",
                    "split": split,
                    "pair": p["name"],
                    "rgb": p["rgb"],
                    "tir": p["tir"],
                    "expr": expr,
                    "targets": targets,
                    "type": kind,
                    "illumination": p["illumination"],
                    "brightness": p["brightness"],
                }
            )
    return rows


def load(split: str) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"unknown dvref split: {split}")
    with open(os.path.join(OUT, f"{split}.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    return [
        {
            "dataset": "dvref",
            "split": split,
            "sensors": {"rgb": os.path.join(ROOT, r["rgb"]), "tir": os.path.join(ROOT, r["tir"])},
            "expr": r["expr"],
            "targets": r["targets"],
            "id": r["id"],
            "type": r["type"],
            "illumination": r["illumination"],
            "width": dv.WIDTH,
            "height": dv.HEIGHT,
        }
        for r in rows
    ]
