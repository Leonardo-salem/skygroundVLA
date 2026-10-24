"""DroneVehicle (arXiv 2003.02437): aerial RGB-infrared image pairs with oriented vehicle boxes, five classes.

Raw images are 840 x 712 with a 100 px white border; `scripts/prepare_dronevehicle.py` writes 640 x 512 crops and a
manifest (`MANIFEST`, one pair per line) that the referring-expression set is generated from. RGB and infrared are
labelled separately; the infrared labels are used, because at night they hold the vehicles that RGB does not show.
The two images line up within a few pixels, so one set of boxes serves both.
"""

import json
import os
import xml.etree.ElementTree as ET

from skyground_vla.data import ROOT

RAW = os.path.join(ROOT, "dronevehicle")
CROPPED = os.path.join(RAW, "cropped")
MANIFEST = os.path.join(RAW, "manifest.jsonl")
EXCLUDED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dronevehicle_excluded.txt")
BORDER = 100
WIDTH, HEIGHT = 640, 512
SPLITS = ("train", "val", "test")
CLASSES = {"car": "car", "truck": "truck", "bus": "bus", "van": "van", "feright car": "freight car"}
# Mean grey level of the cropped RGB image; DroneVehicle has no day/night field.
NIGHT, DAY = 40, 100


def raw_paths(split: str, name: str) -> dict:
    """The raw RGB and infrared images and the infrared label of one pair."""
    return {
        "rgb": os.path.join(RAW, split, f"{split}img", f"{name}.jpg"),
        "tir": os.path.join(RAW, split, f"{split}imgr", f"{name}.jpg"),
        "label": os.path.join(RAW, split, f"{split}labelr", f"{name}.xml"),
    }


def _polygon_area(xs, ys):
    return abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs)))) / 2


def read_label(path: str) -> tuple[list[dict], bool]:
    """Axis-aligned boxes in cropped pixels with their classes and true (oriented) areas, and whether every object has
    a box and a known class.

    Boxes are clipped to the crop; ones left under 2 px on a side are dropped (objects in the white border). The area
    is the polygon's, not the box's: a diagonal vehicle has a much larger axis-aligned box than a straight one.
    """
    objects, complete = [], True
    for o in ET.parse(path).getroot().iter("object"):
        name = CLASSES.get(o.findtext("name").replace("_", " ").strip())
        poly, box = o.find("polygon"), o.find("bndbox")
        if poly is not None:
            xs = [float(poly.findtext(f"x{i}")) for i in range(1, 5)]
            ys = [float(poly.findtext(f"y{i}")) for i in range(1, 5)]
            area = _polygon_area(xs, ys)
        elif box is not None:
            xs = [float(box.findtext("xmin")), float(box.findtext("xmax"))]
            ys = [float(box.findtext("ymin")), float(box.findtext("ymax"))]
            area = (xs[1] - xs[0]) * (ys[1] - ys[0])
        else:
            complete = False
            continue
        if name is None:
            complete = False
            continue
        x1, y1 = max(min(xs) - BORDER, 0), max(min(ys) - BORDER, 0)
        x2, y2 = min(max(xs) - BORDER, WIDTH), min(max(ys) - BORDER, HEIGHT)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            objects.append({"class": name, "box": [x1, y1, x2, y2], "area": round(area, 1)})
    return objects, complete


def illumination(brightness: float) -> str:
    return "night" if brightness < NIGHT else "day" if brightness >= DAY else "lit night"


def pairs(split: str) -> list[dict]:
    """The prepared pairs of one official split, from the manifest."""
    with open(MANIFEST) as f:
        return [p for p in map(json.loads, f) if p["split"] == split]
