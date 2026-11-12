"""A smooth video of a D4 flight, for watching (#100). The simulator is paused between frames, so every frame of a
30 fps recording is captured; the drone flies faster than in the measured flight. Every --ask seconds the D3 model
gets a sentence; its box then stays on the car it picked until the next question, moved each frame onto that car's
blob in the synthetic thermal frame, as a tracker would. Not a measurement: the paused simulator is not real time.

    python scripts/d4_movie.py --adapter runs/d3_lora_rgbt/step-106 --out data/guide/d4/movie_rgbt.mp4
"""

import argparse
import os
import random
import subprocess
import tempfile
import time

import cv2
import numpy as np
from d4_flight import vehicle_boxes
from PIL import Image, ImageDraw, ImageFont

from skyground_vla import inference
from skyground_vla.data import m3ot
from skyground_vla.metrics.selective import confidence
from skyground_vla.metrics.tracking import lock
from skyground_vla.sim import airsim as sim

W, H = 1280, 720
GREEN, RED, WHITE, GREY = (60, 220, 90), (235, 70, 70), (255, 255, 255), (170, 178, 190)


def _follow(box, blobs, reach=25.0):
    """The blob nearest to the box's centre, if within reach (pixels), else None."""
    if box is None or not blobs:
        return None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    d, best = min((np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy), b) for b in blobs)
    return best if d <= reach else None


def _render(rgb, tir, t, ask):
    frame = Image.new("RGB", (W, H), (18, 22, 28))
    view = rgb.resize((900, 720), Image.BICUBIC)
    inset = tir.resize((360, 288), Image.BICUBIC)
    sx, sy, ix, iy = 900 / 640, 720 / 512, 360 / 640, 288 / 512
    font = ImageFont.load_default
    if ask:
        colour = GREEN if ask["right"] else RED
        for im, kx, ky in ((view, sx, sy), (inset, ix, iy)):
            d = ImageDraw.Draw(im)
            if ask["target"] is not None:
                d.rectangle(
                    [ask["target"][0] * kx, ask["target"][1] * ky, ask["target"][2] * kx, ask["target"][3] * ky],
                    outline=WHITE,
                    width=2,
                )
            if ask["box"] is not None:
                d.rectangle(
                    [ask["box"][0] * kx, ask["box"][1] * ky, ask["box"][2] * kx, ask["box"][3] * ky],
                    outline=colour,
                    width=4,
                )
    frame.paste(view, (0, 0))
    frame.paste(inset, (W - 370, H - 300))
    draw = ImageDraw.Draw(frame)
    x = 915
    draw.text((x, 16), f"AirSim, 60 m, t = {t:4.1f} s", fill=GREY, font=font(20))
    if ask:
        draw.text((x, 60), "Question:", fill=GREY, font=font(22))
        words, line, lines = ask["expr"].split(), "", []
        for w in words:
            if len(line + " " + w) > 20:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        lines.append(line)
        for i, ln in enumerate(lines):
            draw.text((x, 90 + 36 * i), ln, fill=WHITE, font=font(32))
        y = 100 + 36 * len(lines)
        draw.text(
            (x, y),
            "Model: right car" if ask["right"] else "Model: wrong car",
            fill=GREEN if ask["right"] else RED,
            font=font(30),
        )
        draw.text((x, y + 42), f"confidence {ask['conf']:.2f}", fill=GREY, font=font(20))
        draw.text((x, y + 80), "white box: the true car", fill=GREY, font=font(18))
        draw.text((x, y + 104), "coloured box: the model's pick", fill=GREY, font=font(18))
    draw.text((W - 370, H - 326), "synthetic thermal (cars drawn hot)", fill=GREY, font=font(18))
    return frame


def main():
    p = argparse.ArgumentParser(description="Smooth video of a D4 flight with the model in the loop.")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--sensors", nargs="+", default=["rgb", "tir"])
    p.add_argument("--height", type=float, default=60.0)
    p.add_argument("--speed", type=float, default=6.0, help="m/s, north")
    p.add_argument("--seconds", type=int, default=40)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--ask", type=float, default=2.0, help="seconds between questions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    model = inference.load_model(args.model, args.adapter)
    processor = inference.load_processor(args.model)
    tmp = tempfile.mkdtemp()
    client = sim.connect()
    client.reset()
    client.enableApiControl(True)
    client.armDisarm(True)
    sim.set_heat(client)
    sim.take_off(client, args.height)
    client.simPause(True)
    client.moveByVelocityZAsync(args.speed, 0, -args.height, args.seconds + 10)
    rng = random.Random(args.seed)
    raw = os.path.join(tmp, "raw.mp4")
    video = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    every = round(args.ask * args.fps)
    ask, n_right, n_asked = None, 0, 0
    for k in range(args.seconds * args.fps):
        frames = sim.frames(client)
        blobs = vehicle_boxes(frames["tir"])
        if k % every == 0:
            q = m3ot.question(blobs, *frames["rgb"].size, rng)
            if q:
                _, expr, target = q
                paths = {}
                for s in args.sensors:
                    paths[s] = os.path.join(tmp, f"{s}.png")
                    frames[s].save(paths[s])
                (ans,) = inference.predict(
                    model, processor, [{"sensors": paths, "expr": expr}], 1, 64, "plain", sensors=tuple(args.sensors)
                )
                right = lock(ans["pred"], target) == "right"
                pick = ans["pred"][0] if ans["pred"] else None
                ask = {
                    "expr": expr,
                    "target": target,
                    "box": _follow(pick, blobs) or pick,
                    "right": right,
                    "conf": confidence(ans["token_logprobs"], "mean"),
                }
                n_asked += 1
                n_right += right
        elif ask:
            ask["target"] = _follow(ask["target"], blobs)
            ask["box"] = _follow(ask["box"], blobs)
        image = _render(frames["rgb"], frames["tir"], k / args.fps, ask)
        video.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        client.simContinueForTime(1 / args.fps)
        while not client.simIsPause():
            time.sleep(0.002)
    video.release()
    client.simPause(False)
    client.reset()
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
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            args.out,
        ],
        check=True,
    )
    print(f"{args.out}: {os.path.getsize(args.out) // 1024} KB, {n_right} of {n_asked} right")


if __name__ == "__main__":
    main()
