"""Crops every DroneVehicle pair to 640 x 512, writes the manifest and the list of excluded pairs.

Excluded: pairs damaged in the archive (the mirror's train.zip has bad CRCs; its SHA-256 matches the published one),
and val / test pairs whose infrared image is a near-duplicate of a train one (thumbnail correlation above 0.95).
"""

import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageStat

from skyground_vla.data import ROOT
from skyground_vla.data import dronevehicle as dv

NEAR_DUPLICATE = 0.95


def _crop(path):
    image = Image.open(path).convert("RGB")
    return image.crop((dv.BORDER, dv.BORDER, dv.BORDER + dv.WIDTH, dv.BORDER + dv.HEIGHT))


def _prepare(job):
    split, name = job
    raw = dv.raw_paths(split, name)
    try:
        crops = {k: _crop(raw[k]) for k in ("rgb", "tir")}
    except OSError as e:
        return {"split": split, "name": name, "error": str(e)}
    out = {}
    for k, im in crops.items():
        out[k] = os.path.join(dv.CROPPED, split, k, f"{name}.jpg")
        os.makedirs(os.path.dirname(out[k]), exist_ok=True)
        im.save(out[k], quality=95)
    objects, complete = dv.read_label(raw["label"])
    rgb_objects, _ = dv.read_label(raw["label"].replace(f"{split}labelr", f"{split}label"))
    brightness = ImageStat.Stat(crops["rgb"].convert("L")).mean[0]
    thumb = np.asarray(crops["tir"].convert("L").resize((32, 26), Image.BILINEAR), np.float32).ravel()
    thumb = (thumb - thumb.mean()) / (np.linalg.norm(thumb - thumb.mean()) + 1e-6)
    return {
        "split": split,
        "name": name,
        "rgb": os.path.relpath(out["rgb"], ROOT),
        "tir": os.path.relpath(out["tir"], ROOT),
        "objects": objects,
        "complete": complete,
        "rgb_objects": len(rgb_objects),
        "brightness": round(brightness, 1),
        "illumination": dv.illumination(brightness),
        "thumb": thumb,
    }


def main():
    jobs = [
        (s, os.path.basename(f)[:-4]) for s in dv.SPLITS for f in sorted(glob.glob(f"{dv.RAW}/{s}/{s}labelr/*.xml"))
    ]
    with ProcessPoolExecutor(20) as ex:
        pairs = list(ex.map(_prepare, jobs, chunksize=64))
    excluded = [(p["split"], p["name"], "damaged in the archive") for p in pairs if "error" in p]
    pairs = [p for p in pairs if "error" not in p]
    train = [p for p in pairs if p["split"] == "train"]
    train_thumbs = np.stack([p["thumb"] for p in train])
    keep = []
    for p in pairs:
        if p["split"] != "train":
            sim = train_thumbs @ p["thumb"]
            if sim.max() > NEAR_DUPLICATE:
                excluded.append((p["split"], p["name"], f"near-duplicate of train {train[int(sim.argmax())]['name']}"))
                continue
        keep.append(p)
    with open(dv.MANIFEST, "w") as f:
        for p in keep:
            f.write(json.dumps({k: v for k, v in p.items() if k != "thumb"}) + "\n")
    with open(dv.EXCLUDED, "w") as f:
        f.write("".join(f"{s} {n} {r}\n" for s, n, r in sorted(excluded)))
    print(f"{len(keep)} pairs kept, {len(excluded)} excluded")


if __name__ == "__main__":
    main()
