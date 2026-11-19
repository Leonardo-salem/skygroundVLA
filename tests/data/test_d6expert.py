import json

import numpy as np
import pytest
from PIL import Image

from skyground_vla.data import d6expert


def step(n, e, word, visible=True, height=40.0, yaw=0.0, vn=0.0, ve=0.0, vd=0.0):
    drone = {"n": n, "e": e, "height": height, "yaw": yaw, "vn": vn, "ve": ve, "vd": vd}
    return {"drone": drone, "word": word, "velocity": [0.0, 0.0, 0.0, 0.0], "box": [1, 2, 30, 40], "visible": visible}


def record(tmp_path, light):
    folder = tmp_path / "ep"
    folder.mkdir()
    steps = [step(10.0, 20.0, "forward"), step(15.0, 20.0, "down", visible=False), step(15.0, 20.0, "finished")]
    with open(folder / "steps.jsonl", "w") as f:
        for k, s in enumerate(steps):
            s["rgb"], s["tir"] = f"rgb_{k:04d}.jpg", f"tir_{k:04d}.png"
            Image.new("RGB", (64, 48), (200, 180, 160)).save(folder / s["rgb"])
            Image.new("L", (64, 48), 90).save(folder / s["tir"])
            f.write(json.dumps(s) + "\n")
    episode = {"id": "train-track-07", "task": "track", "light": light, "start": [10.0, 20.0]}
    episode["instruction"] = "Follow the green car and stop right above it."
    return folder, episode


def test_samples_carry_history_pose_box_and_word(tmp_path):
    folder, episode = record(tmp_path, "day")
    rows = d6expert.episode_samples(str(folder), episode, "train")
    assert [r["word"] for r in rows] == ["forward", "down", "finished"]
    assert [r["history"] for r in rows] == [[], ["forward"], ["forward", "down"]]
    assert rows[0]["pose"] == {"height": 40.0, "forward": 0.0, "right": 0.0, "speed": (0.0, 0.0, 0.0)}
    assert rows[1]["pose"]["forward"] == 5.0
    assert rows[0]["targets"] == [[1, 2, 30, 40]] and rows[1]["targets"] == []
    assert rows[0]["sensors"]["rgb"].endswith("rgb_0000.jpg")
    assert rows[0]["expr"] == episode["instruction"]


def test_history_keeps_the_last_five(tmp_path):
    folder, episode = record(tmp_path, "day")
    lines = [json.loads(line) for line in open(folder / "steps.jsonl")]
    with open(folder / "steps.jsonl", "w") as f:
        for k in range(8):
            f.write(json.dumps({**lines[0], "word": f"w{k}"}) + "\n")
    rows = d6expert.episode_samples(str(folder), episode, "train")
    assert rows[-1]["history"] == ["w2", "w3", "w4", "w5", "w6"]


def test_low_light_frames_are_darkened_once(tmp_path):
    folder, episode = record(tmp_path, "low")
    rows = d6expert.episode_samples(str(folder), episode, "train")
    dark = rows[0]["sensors"]["rgb"]
    assert dark.endswith("rgb_low_0000.jpg")
    assert (
        np.asarray(Image.open(dark).convert("L")).mean()
        < 0.5 * np.asarray(Image.open(folder / "rgb_0000.jpg").convert("L")).mean()
    )
    again = d6expert.episode_samples(str(folder), episode, "train")
    assert again[0]["sensors"]["rgb"] == dark


def test_speed_is_in_the_heading_frame():
    s = step(0.0, 0.0, "forward", yaw=90.0, vn=0.0, ve=3.0, vd=-1.0)
    f, r, d = d6expert.pose(s, (0.0, 0.0))["speed"]
    assert f == pytest.approx(3.0) and r == pytest.approx(0.0, abs=1e-9) and d == -1.0


def test_dev_is_about_a_tenth_and_stable():
    ids = [f"train-search-{i:03d}" for i in range(1000)]
    dev = [i for i in ids if d6expert.split_of(i) == "dev"]
    assert 70 <= len(dev) <= 130
    assert dev == [i for i in ids if d6expert.split_of(i) == "dev"]


@pytest.mark.data
def test_the_pilot_loads():
    rows = d6expert.load("train") + d6expert.load("dev")
    assert rows and all(r["word"] for r in rows)
    assert {r["split"] for r in rows} <= {"train", "dev"}
