"""A smooth video of a traced D5 flight (`scripts/d5_fly.py --trace`), for watching. The flight logged the drone's
pose and the tracked box at every control step (10 Hz); this replays it at 30 fps in a world started without a
drone (`scripts/airsim.sh AirSimNH cv`), the camera placed at the pose interpolated between steps, tilt included,
so the picture is what the drone's camera saw. Boxes are interpolated the same way; the questions to the model and
the operator come from the flight's record. Low-light episodes are darkened as in the flight.

    PYTHONPATH=. .venv/bin/python scripts/d5_movie.py --run data/runs/d5_val/x --id val-approach-00 \
        --out data/guide/d5/approach.mp4
"""

import argparse
import json
import math
import os
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from skyground_vla.scenarios import airsim_nh as nh
from skyground_vla.sim import airsim as sim

W, H = 1280, 720
GREEN, RED, AMBER, WHITE, GREY = (60, 220, 90), (235, 70, 70), (240, 190, 60), (255, 255, 255), (170, 178, 190)
SHOW_S = 1.5  # seconds a question's outcome stays on screen


def _between(steps, t):
    """The two steps around time t and the share of the way from the first to the second."""
    i = max(0, min(len(steps) - 2, np.searchsorted([s["t"] for s in steps], t) - 1))
    a, b = steps[i], steps[i + 1]
    k = 0.0 if b["t"] <= a["t"] else min(1.0, max(0.0, (t - a["t"]) / (b["t"] - a["t"])))
    return a, b, k


def _mix(u, v, k):
    return [x + k * (y - x) for x, y in zip(u, v, strict=True)]


def _wrap(text, width):
    lines, line = [], ""
    for w in text.split():
        if line and len(line) + 1 + len(w) > width:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return lines + [line]


def _status(events, t, box):
    """(text, colour) for time t: the latest question's outcome for SHOW_S seconds, else what the drone is doing."""
    recent = [e for e in events if e["t"] <= t]
    last = recent[-1] if recent else None
    if last and t - last["t"] < SHOW_S:
        if last["event"] == "lost":
            return "Tracker lost the car: looking again", AMBER
        if last["event"] == "edge":
            return "Car at the picture's edge: flying closer", AMBER
        if last["event"] == "refresh":
            return ("Model checked again: same car", GREEN) if last["kept"] else ("Model checked again", GREY)
        if not last.get("pred"):
            return "Model: no matching car in view", GREY
        if last["asked"]:
            return ("Operator: yes, that car", GREEN) if last["lock"] else ("Operator: no, not that car", RED)
        return f"Model sure ({last['conf']:.2f}): locked", GREEN
    if box is not None:
        return "Following", GREEN
    return ("Searching" if not any(e["event"] == "lost" for e in recent) else "Looking again"), GREY


def _render(rgb, box, episode, t, height, distance, status, finished):
    frame = Image.new("RGB", (W, H), (18, 22, 28))
    view = rgb.resize((900, 720), Image.BICUBIC)
    if box is not None:
        sx, sy = 900 / rgb.width, 720 / rgb.height
        ImageDraw.Draw(view).rectangle(
            [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy], outline=GREEN if not finished else WHITE, width=4
        )
    frame.paste(view, (0, 0))
    d = ImageDraw.Draw(frame)
    font = ImageFont.load_default
    x = 920
    d.text((x, 16), f"AirSim, t = {t:5.1f} s", fill=GREY, font=font(20))
    d.text((x, 56), "Instruction:", fill=GREY, font=font(22))
    lines = _wrap(episode["instruction"], 19)
    for i, ln in enumerate(lines):
        d.text((x, 86 + 34 * i), ln, fill=WHITE, font=font(30))
    y = 100 + 34 * len(lines)
    text, colour = status
    for i, ln in enumerate(_wrap(text, 22)):
        d.text((x, y + 30 * i), ln, fill=colour, font=font(26))
    y += 110
    d.text((x, y), f"height {height:5.1f} m", fill=WHITE, font=font(24))
    d.text((x, y + 34), f"to the car {distance:5.1f} m", fill=WHITE, font=font(24))
    if finished:
        d.text((x, y + 90), "Finished", fill=GREEN, font=font(34))
    d.text((x, H - 80), "green box: the car the drone", fill=GREY, font=font(18))
    d.text((x, H - 56), "is following", fill=GREY, font=font(18))
    if episode["light"] == "low":
        d.text((x, H - 30), "simulated low light", fill=GREY, font=font(18))
    return frame


def main():
    p = argparse.ArgumentParser(description="Smooth video of a traced D5 flight.")
    p.add_argument("--run", required=True, help="d5_fly.py --out folder of a traced flight")
    p.add_argument("--id", required=True, help="episode id")
    p.add_argument("--flight", type=int, default=0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    record = next(
        json.loads(line)
        for line in open(os.path.join(args.run, "episodes.jsonl"))
        if json.loads(line)["id"] == args.id and json.loads(line)["flight"] == args.flight
    )
    split = args.id.split("-")[0]
    episode = next(
        json.loads(line)
        for line in open(os.path.join(os.path.dirname(nh.__file__), f"airsim_nh_{split}.jsonl"))
        if json.loads(line)["id"] == args.id
    )
    steps = [
        json.loads(line) for line in open(os.path.join(args.run, "trace", f"{args.id}_{args.flight}", "steps.jsonl"))
    ]
    events = record["events"]

    import airsim

    client = sim.connect(fly=False)
    for name in client.simListSceneObjects():
        if name.startswith(nh.TARGET):
            client.simDestroyObject(name)
    target = episode["target"]
    if target["kind"] == "spawned":
        pose = airsim.Pose(
            airsim.Vector3r(target["x"], target["y"], target["z"]),
            airsim.to_quaternion(0, 0, math.radians(target["heading"])),
        )
        name = client.simSpawnObject(nh.TARGET, "Car_01", pose, airsim.Vector3r(1, 1, 1), False)
        client.simSetObjectMaterialFromTexture(name, os.path.join(nh.TEXTURES, f"{target['colour']}.png"))
    tmp = tempfile.mkdtemp()
    raw = os.path.join(tmp, "raw.mp4")
    video = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    end = steps[-1]["t"]
    hold = 2.0 if record["finished"] else 0.0  # stay on the last frame a moment after finishing
    for k in range(int((end + hold) * args.fps) + 1):
        t = min(k / args.fps, end)
        a, b, f = _between(steps, t)
        xyz = _mix(a["xyz"], b["xyz"], f)
        q = np.array(_mix(a["q"], b["q"], f))
        q /= np.linalg.norm(q)
        client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(*xyz), airsim.Quaternionr(q[1], q[2], q[3], q[0])), True)
        nh.move_target(client, episode, t)
        rgb = sim.frames(client, ("rgb",))["rgb"]
        if episode["light"] == "low":
            rgb = nh.low_light(rgb, seed=k)
        box = _mix(a["box"], b["box"], f) if a["box"] and b["box"] else (a["box"] if f < 0.5 else b["box"])
        tx, ty, tz = nh.target_position(episode, t)
        finished = record["finished"] and k / args.fps >= end
        image = _render(
            rgb,
            box,
            episode,
            t,
            tz - xyz[2],
            math.dist(xyz, (tx, ty, tz)),
            _status(events, t, box),
            finished,
        )
        video.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    video.release()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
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
    print(args.out, f"{k + 1} frames")


if __name__ == "__main__":
    main()
