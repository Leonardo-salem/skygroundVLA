"""A short, readable video of a D4 flight for the guide page (#100): an intro card, then for every --every-th question
a card held for a few seconds (the question, the camera view with thick boxes, close-ups of the true car and of the
model's pick, the verdict), with the flight between questions fast-forwarded.

    python scripts/d4_highlights.py runs/d4_flight/rgbt --out data/guide/d4/highlights_rgbt.mp4
"""

import argparse
import json
import os
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
FPS = 25
HOLD_S = 3.0
FAST = 5  # fast-forward factor between questions
CROP = 40  # half-size of a close-up in source pixels
GREEN, RED, WHITE = (60, 220, 90), (235, 70, 70), (255, 255, 255)


def _font(size):
    return ImageFont.load_default(size=size)


def _card(rgb, tir, q, n, total, t):
    """One question: camera view with boxes on the left, close-ups, thermal thumbnail and verdict on the right."""
    card = Image.new("RGB", (W, H), (18, 22, 28))
    draw = ImageDraw.Draw(card)
    right = q["lock"] == "right"
    pick = q["pred"][0] if q["pred"] else None
    scale = 1.25  # 640 x 512 -> 800 x 640
    view = rgb.resize((round(640 * scale), round(512 * scale)), Image.BICUBIC)
    vd = ImageDraw.Draw(view)
    vd.rectangle([v * scale for v in q["target"]], outline=WHITE, width=3)
    if pick:
        vd.rectangle([v * scale for v in pick], outline=GREEN if right else RED, width=3)
    card.paste(view, (20, 60))
    draw.text(
        (20, 14), f"Question {n} of {total}   (t = {t:.0f} s of the flight)", fill=(170, 178, 190), font=_font(22)
    )
    x0 = 840
    draw.text((x0, 60), "Question:", fill=(170, 178, 190), font=_font(22))
    draw.text((x0, 88), f'"{q["expr"]}"', fill=WHITE, font=_font(30))
    verdict = "right car" if right else "wrong car"
    draw.text((x0, 140), f"Model: {verdict}", fill=GREEN if right else RED, font=_font(30))
    draw.text((x0, 180), f"confidence {q['conf_mean']:.2f}", fill=(170, 178, 190), font=_font(20))
    crops = [("true car (white)", q["target"])]
    if pick and not right:
        crops.append(("model's pick (red)", pick))
    elif pick:
        crops = [("true car (white) = model's pick (green)", q["target"])]
    y = 220
    for label, box in crops:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        win = (round(cx) - CROP, round(cy) - CROP, round(cx) + CROP, round(cy) + CROP)
        size = 200 if len(crops) > 1 else 300
        crop = rgb.crop(win).resize((size, size), Image.NEAREST)
        cd = ImageDraw.Draw(crop)
        k = size / (2 * CROP)
        for b, c in ((q["target"], WHITE), (pick, GREEN if right else RED)):
            if b:
                cd.rectangle(
                    [(b[0] - win[0]) * k, (b[1] - win[1]) * k, (b[2] - win[0]) * k, (b[3] - win[1]) * k],
                    outline=c,
                    width=3,
                )
        draw.text((x0, y), "close-up: " + label, fill=(170, 178, 190), font=_font(18))
        card.paste(crop, (x0, y + 24))
        y += size + 40
    thumb = tir.resize((160, 128))
    td = ImageDraw.Draw(thumb)
    td.rectangle([v / 4 for v in q["target"]], outline=WHITE, width=1)
    card.paste(thumb, (W - 180, H - 160))
    draw.text((W - 180, H - 184), "synthetic thermal", fill=(170, 178, 190), font=_font(16))
    return card


def _text_card(lines):
    card = Image.new("RGB", (W, H), (18, 22, 28))
    draw = ImageDraw.Draw(card)
    y = 170
    for text, size, colour in lines:
        draw.text((80, y), text, fill=colour, font=_font(size))
        y += size + 22
    return card


def main():
    p = argparse.ArgumentParser(description="Readable highlights of a D4 flight.")
    p.add_argument("run", help="output folder of scripts/d4_flight.py")
    p.add_argument("--every", type=int, default=5, help="show every n-th question")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in open(os.path.join(args.run, "steps.jsonl"))]
    metrics = json.load(open(os.path.join(args.run, "metrics.json")))
    queries = [r for r in rows if "query" in r]
    shown = queries[:: args.every]
    right_all = sum(r["query"]["lock"] == "right" for r in queries)
    fps_run = metrics["fps"]

    flight = cv2.VideoCapture(os.path.join(args.run, "flight.mp4"))
    flight_frames = []
    while True:
        ok, f = flight.read()
        if not ok:
            break
        flight_frames.append(f)

    tmp = tempfile.mkdtemp()
    raw = os.path.join(tmp, "raw.mp4")
    video = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    def put(image, seconds):
        frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        for _ in range(round(seconds * FPS)):
            video.write(frame)

    thermal = "RGB + synthetic thermal" if "tir" in metrics["sensors"] else "RGB only"
    put(
        _text_card(
            [
                ("Simulated drone flight (AirSim), 60 m up, flying north at 3 m/s", 30, WHITE),
                (f"Model: our D3 grounding model ({thermal}), never trained on the simulator", 24, (200, 205, 215)),
                ("Every second it gets a sentence and must box that one car.", 24, (200, 205, 215)),
                (
                    "White box: the true car.  Green: the model picked it.  Red: it picked another car.",
                    24,
                    (200, 205, 215),
                ),
                (
                    f"Shown: every {args.every}th question ({len(shown)} of {len(queries)}), with the flight fast-forwarded {FAST}x in between.",
                    22,
                    (170, 178, 190),
                ),
                (
                    f"Over all {len(queries)} questions: {right_all} right ({100 * right_all / len(queries):.0f}%).",
                    22,
                    (170, 178, 190),
                ),
            ]
        ),
        6,
    )
    for n, r in enumerate(shown, 1):
        k = r["step"]
        q = r["query"]
        rgb = Image.open(os.path.join(args.run, "frames", f"{k:04d}_rgb.png")).convert("RGB")
        tir_path = os.path.join(args.run, "frames", f"{k:04d}_tir.png")
        tir = Image.open(tir_path).convert("RGB") if os.path.exists(tir_path) else rgb
        put(_card(rgb, tir, q, n, len(shown), k / fps_run), HOLD_S)
        end = shown[n]["step"] if n < len(shown) else len(flight_frames)
        for f in flight_frames[k + 5 : end : max(1, round(FAST * fps_run / FPS))]:
            frame = np.zeros((H, W, 3), np.uint8)
            fh, fw = f.shape[:2]
            s = min(W / fw, H / fh)
            f = cv2.resize(f, (round(fw * s), round(fh * s)))
            y0, x0 = (H - f.shape[0]) // 2, (W - f.shape[1]) // 2
            frame[y0 : y0 + f.shape[0], x0 : x0 + f.shape[1]] = f
            cv2.putText(frame, f"fast-forward {FAST}x", (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            video.write(frame)
    put(
        _text_card(
            [
                (
                    f"{right_all} of {len(queries)} questions answered with the right car ({100 * right_all / len(queries):.0f}%).",
                    30,
                    WHITE,
                ),
                (
                    "The simulator runs in real time; it pauses while the model answers (about 1 s).",
                    24,
                    (200, 205, 215),
                ),
                (
                    "Next: the model answers in the background while a tracker follows the car (D5).",
                    24,
                    (200, 205, 215),
                ),
            ]
        ),
        4,
    )
    video.release()
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            raw,
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            args.out,
        ],
        check=True,
    )
    print(args.out, os.path.getsize(args.out) // 1024, "KB")


if __name__ == "__main__":
    main()
