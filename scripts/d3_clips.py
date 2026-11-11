"""Animated WebP clips of D3 find-and-track episodes for the guide page (#78): the sentence, the model's box at the
lock with its confidence and, given the operator threshold, whether the system acts alone or asks, then the
tracker's box frame by frame (green on target, red off), next to the thermal image. The window follows the true box,
zoomed, since an 11 px vehicle is invisible in the full frame.

    python scripts/d3_clips.py runs/d3_find_track/val_d3_rgbt/tracks.jsonl --split val --threshold 0.7048 \
        --ids <query id> ... --out DIR
"""

import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont

from skyground_vla.data import m3ot
from skyground_vla.metrics.tracking import on_target

HALF = 80  # window half-size in source pixels
ZOOM = 3
BAR = 66


def _window(box, w, h):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x = min(max(round(cx) - HALF, 0), w - 2 * HALF)
    y = min(max(round(cy) - HALF, 0), h - 2 * HALF)
    return x, y, x + 2 * HALF, y + 2 * HALF


def _panel(image, window, boxes):
    """The window cut from the image, zoomed, with (box, colour) outlines drawn at the zoomed scale."""
    x0, y0 = window[:2]
    panel = image.crop(window).resize((2 * HALF * ZOOM, 2 * HALF * ZOOM), Image.NEAREST)
    draw = ImageDraw.Draw(panel)
    for box, colour in boxes:
        draw.rectangle([(v - o) * ZOOM for v, o in zip(box, (x0, y0, x0, y0), strict=True)], outline=colour, width=2)
    return panel


def _decision(row: dict, threshold: float | None) -> str:
    """The answer, its confidence, and whether the system acts alone or asks the operator (#77)."""
    text = f"answer: {row['lock']} lock"
    if "conf_mean" not in row:
        return text
    text += f", confidence {row['conf_mean']:.4f}"
    if threshold is None:
        return text
    if row["conf_mean"] >= threshold:
        return text + f" >= {threshold:.4f}: acts alone"
    return text + f" < {threshold:.4f}: asks the operator (box shown for confirmation)"


def clip(row: dict, query: dict, tracks: dict, split: str, threshold: float | None = None) -> list[Image.Image]:
    name, start = row["sequence"], row["frame"]
    font = ImageFont.load_default(size=15)
    decision = _decision(row, threshold)
    frames = []
    for k, f in enumerate(range(start, start + m3ot.FOLLOW + 1)):
        paths = m3ot.frame_paths(name, split, f)
        rgb, tir = (Image.open(paths[s]).convert("RGB") for s in ("rgb", "tir"))
        truth = tracks[f][row["track"]]
        window = _window(truth, *rgb.size)
        pred = (row.get("boxes") or [None] * (m3ot.FOLLOW + 1))[k]
        boxes = [(truth, "white")]
        if pred is not None:
            boxes.append((pred, "lime" if on_target(pred, truth) else "red"))
        side = 2 * HALF * ZOOM
        frame = Image.new("RGB", (2 * side + 8, side + BAR), "black")
        frame.paste(_panel(rgb, window, boxes), (0, BAR))
        frame.paste(_panel(tir, window, []), (side + 8, BAR))
        draw = ImageDraw.Draw(frame)
        draw.text((6, 4), f'"{query["expr"]}"', fill="white", font=font)
        draw.text((6, 24), decision, fill="white", font=font)
        draw.text((6, 44), f"t = {k / m3ot.FPS:.1f} s   RGB (white: true box)   thermal", fill="#bbbbbb", font=font)
        frames.append(frame)
    return frames


def main():
    p = argparse.ArgumentParser(description="Render find-and-track episodes as animated WebP clips.")
    p.add_argument("tracks", help="tracks.jsonl written by track.py")
    p.add_argument("--split", default="val")
    p.add_argument("--ids", nargs="+", required=True, help="query ids to render")
    p.add_argument("--threshold", type=float, help="operator threshold on the mean confidence, to label each answer")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows = {r["id"]: r for r in map(json.loads, open(args.tracks)) if "id" in r}
    queries = {q["id"]: q for q in m3ot.load(args.split)}
    os.makedirs(args.out, exist_ok=True)
    tracks = {}
    for i in args.ids:
        row = rows[i]
        if row["sequence"] not in tracks:
            tracks[row["sequence"]] = m3ot.tracks(row["sequence"], args.split)
        frames = clip(row, queries[i], tracks[row["sequence"]], args.split, args.threshold)
        path = os.path.join(args.out, i.replace("/", "_") + ".webp")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=1000 // m3ot.FPS, loop=0, quality=80)
        print(path, os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    main()
