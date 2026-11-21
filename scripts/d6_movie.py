"""Side-by-side videos of D6 flights (`scripts/d6_fly.py --trace`) of the same episode by different models, for
watching. A trace holds the drone's pose and the model's word at every step (about 1 s apart); each flight is replayed
in a world started without a drone (`scripts/airsim.sh AirSimNH cv`), the camera placed at the pose interpolated
between steps, tilt included, and the driving target moved by the episode clock, so every frame is rendered and shows
what the drone's camera saw. Played at --speed times real time, 30 fps; each panel shows its model's current word and
holds its last frame with the outcome once that flight ends. Low-light frames are darkened as in the flight, then
brightened 3x for viewing. Start a fresh world for each video: spawning the target again in a world used before once
timed out.

    scripts/airsim.sh AirSimNH cv && PYTHONPATH=. .venv/bin/python scripts/d6_movie.py --id val-approach-01 \
        --flight 0 --runs data/runs/d6_val/sft data/runs/d6_val/dagger1 \
        --labels "Copying (SFT)" "+ corrections (DAgger)" --out data/guide/d6/approach_low.mp4
"""

import argparse
import bisect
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


def _target(client, episode: dict) -> None:
    """The episode's target alone in the world, as in its flight."""
    import airsim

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


def _replay(client, episode: dict, steps: list[dict], speed: float, out: str) -> int:
    """Render one traced flight to out; returns its frame count."""
    import airsim

    times = [s["t"] for s in steps]
    end = times[-1]
    n = int(end / speed * FPS) + 1
    video = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (PW, PH))
    for k in range(n):
        t = min(k * speed / FPS, end)
        i = max(0, min(len(steps) - 2, bisect.bisect_right(times, t) - 1))
        a, b = steps[i], steps[i + 1]
        f = 0.0 if b["t"] <= a["t"] else min(1.0, max(0.0, (t - a["t"]) / (b["t"] - a["t"])))
        xyz = [u + f * (v - u) for u, v in zip(a["xyz"], b["xyz"], strict=True)]
        q = np.array([u + f * (v - u) for u, v in zip(a["q"], b["q"], strict=True)])
        q /= np.linalg.norm(q)
        client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(*xyz), airsim.Quaternionr(q[1], q[2], q[3], q[0])), True)
        nh.move_target(client, episode, t)
        rgb = sim.frames(client, ("rgb",))["rgb"].resize((PW, PH), Image.BICUBIC)
        if episode["light"] == "low":
            rgb = Image.fromarray(cv2.convertScaleAbs(np.asarray(nh.low_light(rgb, seed=k)), alpha=3.0))
        video.write(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
    video.release()
    return n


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
    client = sim.connect(fly=False)
    _target(client, episode)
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
            count = _replay(client, episode, steps, args.speed, raw)
            panels.append({"rec": rec, "steps": steps, "cap": cv2.VideoCapture(raw), "count": count, "frame": None})

        n = max(pl["count"] for pl in panels) + int(HOLD_S * FPS)
        W, H = 2 * M + len(panels) * PW + (len(panels) - 1) * GAP, TOP + LABEL + PH + BOTTOM
        font = ImageFont.load_default
        raw = os.path.join(tmp, "raw.mp4")
        video = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for j in range(n):
            image = Image.new("RGB", (W, H), (16, 19, 24))
            d = ImageDraw.Draw(image)
            d.text((M, 12), episode["instruction"], fill=WHITE, font=font(28))
            light = ", low light (brightened 3x to show it)" if episode["light"] == "low" else ", day"
            d.text((M, 54), f"AirSim, {args.speed:g}x speed{light}", fill=GREY, font=font(20))
            for i, pl in enumerate(panels):
                x = M + i * (PW + GAP)
                ok, f = pl["cap"].read()
                if ok:
                    pl["frame"] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                image.paste(Image.fromarray(pl["frame"]), (x, TOP + LABEL))
                d.text((x, TOP + 6), args.labels[i], fill=WHITE, font=font(24))
                y = TOP + LABEL + PH + 10
                if not ok:
                    text, colour = _outcome(pl["rec"])
                    d.text((x, y), text, fill=colour, font=font(26))
                    continue
                t = min(j * args.speed / FPS, pl["steps"][-1]["t"])
                k = max(0, bisect.bisect_right([s["t"] for s in pl["steps"]], t) - 1)
                d.text((x, y), f"t = {t:5.1f} s", fill=GREY, font=font(22))
                d.text((x + 170, y - 2), f"says: {pl['steps'][k]['word']}", fill=WHITE, font=font(26))
            video.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        video.release()
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-preset", "slow", "-crf", "28"]
            + ["-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out],
            check=True,
        )
    print(args.out, f"{n} frames")


if __name__ == "__main__":
    main()
