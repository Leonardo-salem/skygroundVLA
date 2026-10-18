"""RefDrone (arXiv 2502.00392): referring expressions on VisDrone2019 images with one, several or no target.

Splits: the official val and test, and the official train divided into "train" and "dev". dev holds the images
listed in refdrone_dev.txt, because val has only 7 no-target expressions (all with empty captions), too few to judge
"no match". VisDrone images are frames of video sequences, so dev takes whole sequences: split by image, nearly every
dev image had near-duplicates from the same sequence in train.
"""

import json
import os
import random

from skyground_vla.data import ROOT

ANNOTATIONS = os.path.join(ROOT, "refdrone", "annotations")
IMAGES = os.path.join(ROOT, "refdrone", "visdrone", "data")
DEV_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refdrone_dev.txt")
DEV_FRACTION = 0.1
DEV_SEED = 0
SPLITS = ("train", "dev", "val", "test")


def read_official(official_split: str) -> list[dict]:
    """Samples of one official split (train, val or test)."""
    with open(os.path.join(ANNOTATIONS, f"RefDrone_{official_split}_mdetr.json")) as f:
        d = json.load(f)
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    samples = []
    # One "image" entry per expression; a no-target expression has a single annotation with category_id -1.
    for im in d["images"]:
        targets = []
        for a in anns[im["id"]]:
            if a["category_id"] != -1:
                x, y, w, h = a["bbox"]
                targets.append([x, y, x + w, y + h])
        samples.append(
            {
                "dataset": "refdrone",
                "split": official_split,
                "sensors": {"rgb": os.path.join(IMAGES, im["file_name"])},
                "expr": im["caption"],
                "targets": targets,
                "id": im["id"],
                "file_name": im["file_name"],
                "width": im["width"],
                "height": im["height"],
            }
        )
    return samples


def sequence(file_name: str) -> str:
    """The VisDrone video sequence of an image (file names are sequence_frame_d_id.jpg)."""
    return file_name.split("_")[0]


def dev_images(train_files: list[str]) -> list[str]:
    """The dev images: whole sequences in a seeded order until they hold DEV_FRACTION of the train images, sorted."""
    files = sorted(set(train_files))
    by_sequence = {}
    for f in files:
        by_sequence.setdefault(sequence(f), []).append(f)
    order = sorted(by_sequence)
    random.Random(DEV_SEED).shuffle(order)
    dev = []
    for s in order:
        if len(dev) >= DEV_FRACTION * len(files):
            break
        dev += by_sequence[s]
    return sorted(dev)


def load(split: str) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"unknown refdrone split: {split}")
    if split in ("val", "test"):
        return read_official(split)
    with open(DEV_LIST) as f:
        dev = set(f.read().split())
    samples = [s for s in read_official("train") if (s["file_name"] in dev) == (split == "dev")]
    for s in samples:
        s["split"] = split
    return samples
