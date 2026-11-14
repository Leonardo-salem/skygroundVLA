"""D5's grounding probe (#110): AirSimNH frames with one sentence each, written by scripts/d5_probe.py: the downward
camera at 20-60 m, RGB (half of the frames simulated low light) and synthetic thermal, a painted or a parked car as
the target, its visible box from its own segmentation mask."""

import json
import os

from skyground_vla.data import ROOT

SPLITS = ("val", "val_empty")  # val_empty: frames without the target, the sentence naming an absent colour


def load(split: str) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"unknown d5probe split: {split}")
    rows = []
    for line in open(os.path.join(ROOT, "sim", "d5_probe", split, "samples.jsonl")):
        r = json.loads(line)
        r["sensors"] = {k: os.path.join(ROOT, v) for k, v in r["sensors"].items()}
        rows.append({"dataset": "d5probe", "split": split, "width": 640, "height": 512, **r})
    return rows
