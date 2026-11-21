"""D6's expert demonstrations (#125, recorded by scripts/d6_record.py): one sample per step of a kept episode, the
frames and what the policy is told (instruction, height, position and speed, its last actions), with the expert's
word as the answer and the target's box when it is in view (the grounding part of the step).

Episodes go to "dev" when a hash of their id falls in the last tenth (for teacher-forced action accuracy during
training); the rest are "train". DAgger's recordings (#128: the model flew, the expert labelled each state it
visited) are all "train", so dev stays the same for every round; their history is the model's own words, as in
flight. The RGB frames of low-light episodes are darkened when first read, as the drone sees
them in flight (scenarios.airsim_nh.low_light, seeded by the step), and kept next to the originals.
"""

import hashlib
import json
import math
import os

from skyground_vla.data import ROOT

RUNS = ("expert/pilot",)  # recordings under data/d6/
DAGGER = ("dagger/r1", "dagger/r2")  # DAgger rounds: "d6dagger" adds round 1 to RUNS, "d6dagger2" rounds 1 and 2
HISTORY = 5  # last actions the policy is told
DEV_SHARE = 0.1


def split_of(episode_id: str) -> str:
    """ "dev" for about a tenth of the episodes, by a hash of the id; "train" otherwise."""
    h = int(hashlib.sha1(episode_id.encode()).hexdigest()[:8], 16) / 16**8
    return "dev" if h >= 1 - DEV_SHARE else "train"


def pose(step: dict, start: tuple[float, float]) -> dict:
    """What the policy is told about itself: height above the ground (m), position from the start along the start's
    heading (north) and to its right (m), and velocity in its own heading frame (forward, right, down, m/s)."""
    d = step["drone"]
    y = math.radians(d["yaw"])
    fwd = d["vn"] * math.cos(y) + d["ve"] * math.sin(y)
    right = -d["vn"] * math.sin(y) + d["ve"] * math.cos(y)
    return {
        "height": d["height"],
        "forward": d["n"] - start[0],
        "right": d["e"] - start[1],
        "speed": (fwd, right, d["vd"]),
    }


def _dark(folder: str, name: str, seed: int) -> str:
    """The darkened copy of an RGB frame, written on first use."""
    from PIL import Image

    from skyground_vla.scenarios import airsim_nh as nh

    path = os.path.join(folder, name.replace("rgb_", "rgb_low_"))
    if not os.path.exists(path):
        nh.low_light(Image.open(os.path.join(folder, name)).convert("RGB"), seed=seed).save(path, quality=90)
    return path


def episode_samples(folder: str, episode: dict, split: str) -> list[dict]:
    """The samples of one kept episode, in step order."""
    steps = [json.loads(line) for line in open(os.path.join(folder, "steps.jsonl"))]
    start = tuple(episode["start"])
    out, words = [], []
    for k, s in enumerate(steps):
        rgb = os.path.join(folder, s["rgb"])
        if episode["light"] == "low":
            rgb = _dark(folder, s["rgb"], seed=k + 1)
        out.append(
            {
                "dataset": "d6expert",
                "split": split,
                "sensors": {"rgb": rgb, "tir": os.path.join(folder, s["tir"])},
                "expr": episode["instruction"],
                "targets": [s["box"]] if s["visible"] and s["box"] else [],
                "history": words[-HISTORY:],
                "pose": pose(s, start),
                "word": s["word"],
                "velocity": s["velocity"],
                "episode": episode["id"],
                "step": k,
                "task": episode["task"],
                "light": episode["light"],
            }
        )
        words.append(s.get("did", s["word"]))
    return out


def load(split: str, runs: tuple[str, ...] = RUNS, root: str = ROOT) -> list[dict]:
    """Samples of the kept episodes of a split ("train" or "dev") over the given recordings."""
    out = []
    for run in runs:
        base = os.path.join(root, "d6", run)
        dagger = run.startswith("dagger/")
        for line in open(os.path.join(base, "episodes.jsonl")):
            r = json.loads(line)
            if r["kept"] and (split == "train" if dagger else split_of(r["id"]) == split):
                out += episode_samples(os.path.join(base, r["id"]), r["episode"], split)
    return out
