"""Side-by-side videos of D6 val flights (`scripts/d6_fly.py --trace`) of the same episode by different models, for
watching. A trace holds the frame the model saw and the word it chose once per step (about 1 s apart); the frames are
played at --speed times real time and motion-interpolated to 30 fps, each panel with its model's current word, held
on its last frame with the outcome once that flight ends. Low-light frames are brightened 3x for viewing.

    PYTHONPATH=. .venv/bin/python scripts/d6_movie.py --id val-approach-01 --flight 0 \
        --runs data/runs/d6_val/sft data/runs/d6_val/dagger1 --labels "Copying (SFT)" "+ corrections (DAgger)" \
        --out data/guide/d6/approach_low.mp4
"""

import argparse
import json
import os
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from skyground_vla.scenarios import airsim_nh as nh

FPS = 30
PW, PH = 640, 512
M, GAP, TOP, LABEL, BOTTOM = 16, 16, 92, 40, 76
GREEN, RED, WHITE, GREY = (60, 220, 90), (235, 70, 70), (255, 255, 255), (170, 178, 190)
HOLD_S = 2.5


def _outcome(rec: dict) -> tuple[str, tuple]:
    if rec["success"]:
        return f"Reached the car in {rec['seconds']:.0f} s ({rec['distance_m']:.1f} m)", GREEN
    if rec["collided"]:
        return "Hit something", RED
    if rec["finished"]:
        return f"Said finished {rec['distance_m']:.0f} m from the car", RED
    return f"Time up, {rec['distance_m']:.0f} m from the car", RED


def _interpolate(trace: str, speed: float, out: str) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(speed), "-i", os.path.join(trace, "%05d.jpg")]
        + ["-vf", f"minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:vsbmc=1", "-c:v", "libx264", "-crf", "16", out],
        check=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", required=True)
    p.add_argument("--flight", type=int, default=0)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if len(args.labels) != len(args.runs):
        p.error("one label per run")

    folder = os.path.dirname(nh.__file__)
    split = args.id.split("-")[0]
    (episode,) = [
        e for e in map(json.loads, open(os.path.join(folder, f"airsim_nh_{split}.jsonl"))) if e["id"] == args.id
    ]
    low = episode["light"] == "low"
    panels = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, run in enumerate(args.runs):
            (rec,) = [
                r
                for r in map(json.loads, open(os.path.join(run, "episodes.jsonl")))
                if r["id"] == args.id and r["flight"] == args.flight
            ]
            trace = os.path.join(run, "trace", f"{args.id}_{args.flight}")
            steps = [json.loads(line) for line in open(os.path.join(trace, "steps.jsonl"))]
            raw = os.path.join(tmp, f"{i}.mp4")
            _interpolate(trace, args.speed, raw)
            cap = cv2.VideoCapture(raw)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            panels.append({"rec": rec, "steps": steps, "cap": cap, "count": count, "frame": None})

        n = max(pl["count"] for pl in panels) + int(HOLD_S * FPS)
        W, H = 2 * M + len(panels) * PW + (len(panels) - 1) * GAP, TOP + LABEL + PH + BOTTOM
        font = ImageFont.load_default
        raw = os.path.join(tmp, "raw.mp4")
        video = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for j in range(n):
            image = Image.new("RGB", (W, H), (16, 19, 24))
            d = ImageDraw.Draw(image)
            d.text((16, 12), episode["instruction"], fill=WHITE, font=font(28))
            note = f"AirSim, {args.speed:g}x speed" + (", low light (brightened 3x to show it)" if low else ", day")
            d.text((16, 54), note, fill=GREY, font=font(20))
            for i, pl in enumerate(panels):
                x = M + i * (PW + GAP)
                ok, f = pl["cap"].read()
                if ok:
                    pl["frame"] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                done = not ok
                frame = pl["frame"]
                if low:
                    frame = cv2.convertScaleAbs(frame, alpha=3.0)
                image.paste(Image.fromarray(frame), (x, TOP + LABEL))
                d.text((x, TOP + 6), args.labels[i], fill=WHITE, font=font(24))
                y = TOP + LABEL + PH + 10
                if done:
                    text, colour = _outcome(pl["rec"])
                    d.text((x, y), text, fill=colour, font=font(26))
                else:
                    k = min(int(j / FPS * args.speed), len(pl["steps"]) - 1)
                    t = pl["steps"][k]["t"]
                    d.text((x, y), f"t = {t:5.1f} s", fill=GREY, font=font(22))
                    d.text((x + 170, y - 2), f"says: {pl['steps'][k]['word']}", fill=WHITE, font=font(26))
            video.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        video.release()
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-preset", "slow", "-crf", "31"]
            + ["-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out],
            check=True,
        )
    print(args.out, f"{n} frames")


if __name__ == "__main__":
    main()
