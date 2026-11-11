"""M3OT (Scientific Data 2025): two drones film the same nine scenes from 100-120 m, RGB and infrared at 640 x 512 and
10 fps, every vehicle boxed in every frame with a track ID (MOT format, one class). D3's find-and-track data (#72).

Queries are generated from the RGB labels with DVRef's generator and the one class "vehicle": at a start frame every
STRIDE frames, up to two single-target expressions of different types and, for a tenth of the start frames, a
no-target one, sampled as in DVRef. A target must stay labelled for the FOLLOW frames after its start frame, so its
track can be scored, and must not touch the image border at the start frame: part of it is outside, and in val
labels at the edge stay frozen while the vehicle is gone (#88). Those queries are dropped after sampling, so ids stay
stable. RGB and infrared line up only roughly (boxes of the same vehicle 6-16 px apart); boxes refer to
the RGB image. Splits are M3OT's own, by scene: val is scene 08, test scene 03.
"""

import os
import random

from skyground_vla.data import ROOT, dvref

RAW = os.path.join(ROOT, "m3ot", "M3OT")
WIDTH, HEIGHT = 640, 512
FPS = 10
SPLITS = ("train", "val", "test")
DRONES = ("1", "2")
# The dataset gives no light per scene; set by eye from the frames (2026-11-11).
LIGHT = {s: "day" for s in ("01", "03", "04", "05", "09")} | {s: "dusk" for s in ("06", "07", "08")} | {"02": "night"}
STRIDE = 10
FOLLOW = 50
SINGLE = ("unique", "region", "extreme")
VEHICLE = {"vehicle": "vehicles"}
BORDER = 1  # px from the image edge that counts as touching it


def at_border(box: list[float]) -> bool:
    return box[0] <= BORDER or box[1] <= BORDER or box[2] >= WIDTH - BORDER or box[3] >= HEIGHT - BORDER


def sequences(split: str) -> list[str]:
    """Sequence names of a split: "<drone>-<scene>", e.g. "1-08"."""
    if split not in SPLITS:
        raise ValueError(f"unknown m3ot split: {split}")
    return sorted(name for d in DRONES for name in os.listdir(os.path.join(RAW, d, "rgb", split)))


def _dirs(name: str, split: str) -> tuple[str, str]:
    drone = name.split("-")[0]
    return os.path.join(RAW, drone, "rgb", split, name), os.path.join(RAW, drone, "ir", split, f"{name}T")


def frame_paths(name: str, split: str, frame: int) -> dict:
    rgb, tir = _dirs(name, split)
    return {"rgb": os.path.join(rgb, "img1", f"{frame:06d}.PNG"), "tir": os.path.join(tir, "img1", f"{frame:06d}.PNG")}


def n_frames(name: str, split: str) -> int:
    """Frames that have both images (numbered from 1; one sequence has an RGB frame more than infrared)."""
    return min(len(os.listdir(os.path.join(d, "img1"))) for d in _dirs(name, split))


def tracks(name: str, split: str) -> dict[int, dict[int, list[float]]]:
    """Every vehicle's RGB box by frame: {frame: {track ID: [x1, y1, x2, y2]}}."""
    out = {}
    with open(os.path.join(_dirs(name, split)[0], "gt", "gt.txt")) as f:
        for line in f:
            frame, track, x, y, w, h = line.split(",")[:6]
            x, y, w, h = float(x), float(y), float(w), float(h)
            out.setdefault(int(frame), {})[int(track)] = [x, y, x + w, y + h]
    return out


def at_frame(by_frame: dict[int, dict[int, list]], start: int, seed: str) -> list[tuple[str, str, list, int | None]]:
    """(type, expression, targets, track ID) sampled at one start frame; no-target expressions have no track."""
    objects = by_frame.get(start, {})
    track_of = {tuple(b): t for t, b in objects.items()}
    cands = dvref.candidates([{"class": "vehicle", "box": b} for b in objects.values()], WIDTH, HEIGHT, VEHICLE)

    def followed(box):
        t = track_of[tuple(box)]
        return all(t in by_frame.get(start + k, {}) for k in range(1, FOLLOW + 1))

    single = {k: [(e, tg) for e, tg in cands[k] if len(tg) == 1 and followed(tg[0])] for k in SINGLE}
    picked = dvref.sample({**single, "none": cands["none"]}, random.Random(seed))
    return [(kind, expr, tg, track_of[tuple(tg[0])] if tg else None) for kind, expr, tg in picked]


def question(boxes: list[list[float]], width: int, height: int, rng: random.Random) -> tuple[str, str, list] | None:
    """(type, expression, target box): one single-target sentence about the vehicles in any frame (a simulator's, D4),
    written as M3OT's queries are, the target clear of the image border; None when no such sentence exists."""
    cands = dvref.candidates([{"class": "vehicle", "box": b} for b in boxes], width, height, VEHICLE)

    def clear(b):
        return b[0] > BORDER and b[1] > BORDER and b[2] < width - BORDER and b[3] < height - BORDER

    single = {k: [(e, tg) for e, tg in cands[k] if len(tg) == 1 and clear(tg[0])] for k in SINGLE}
    kinds = [k for k in SINGLE if single[k]]
    if not kinds:
        return None
    kind = rng.choice(kinds)
    expr, targets = rng.choice(single[kind])
    return kind, expr, targets[0]


def load(split: str) -> list[dict]:
    rows = []
    for name in sequences(split):
        by_frame = tracks(name, split)
        for start in range(1, n_frames(name, split) - FOLLOW + 1, STRIDE):
            for k, (kind, expr, targets, track) in enumerate(at_frame(by_frame, start, f"{split}/{name}/{start}")):
                if targets and at_border(targets[0]):
                    continue
                rows.append(
                    {
                        "dataset": "m3ot",
                        "split": split,
                        "sensors": frame_paths(name, split, start),
                        "expr": expr,
                        "targets": targets,
                        "id": f"{split}/{name}/{start:06d}/{k}",
                        "type": kind,
                        "illumination": LIGHT[name.split("-")[1]],
                        "width": WIDTH,
                        "height": HEIGHT,
                        "sequence": name,
                        "frame": start,
                        "track": track,
                    }
                )
    return rows
