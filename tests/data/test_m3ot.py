import os
import random

import pytest

from skyground_vla.data import m3ot


def track(x, y, frames, w=14, h=14):
    return {f: [x, y, x + w, y + h] for f in frames}


def by_frame(tracks):
    out = {}
    for t, boxes in tracks.items():
        for f, b in boxes.items():
            out.setdefault(f, {})[t] = b
    return out


LONG = range(1, 1 + 1 + m3ot.FOLLOW)


def test_targets_are_single_and_followed():
    # all three in the top half; vehicle 3 is the leftmost one but leaves after 10 frames, so it is never a target
    frames = by_frame({1: track(150, 100, LONG), 2: track(500, 60, LONG), 3: track(40, 160, range(1, 11))})
    seen = set()
    for seed in range(200):
        for kind, expr, targets, t in m3ot.at_frame(frames, 1, str(seed)):
            seen.add(kind)
            assert t != 3 and expr != "the leftmost vehicle"
            if kind == "none":
                assert targets == [] and t is None
            else:
                assert len(targets) == 1 and frames[1][t] == targets[0]
                assert "vehicle" in expr and "vehicles" not in expr
    assert {"region", "extreme", "none"} <= seen


def test_only_vehicle_and_empty_frame():
    alone = by_frame({7: track(300, 100, LONG)})
    kinds = {k for s in range(50) for k, *_ in m3ot.at_frame(alone, 1, str(s))}
    assert "unique" in kinds
    assert all(k == "none" for s in range(50) for k, *_ in m3ot.at_frame({}, 1, str(s)))


def test_border():
    assert m3ot.at_border([495, 0, 504, 7]) and m3ot.at_border([630, 300, 640, 310])
    assert not m3ot.at_border([300, 200, 312, 212])


def test_seeded():
    frames = by_frame({1: track(300, 100, LONG), 2: track(500, 400, LONG)})
    assert m3ot.at_frame(frames, 1, "a") == m3ot.at_frame(frames, 1, "a")


@pytest.mark.data
def test_splits():
    counts = {}
    for split in m3ot.SPLITS:
        rows = m3ot.load(split)
        counts[split] = len(rows)
        seqs = {r["sequence"] for r in rows}
        assert seqs == set(m3ot.sequences(split))
        cache = {name: m3ot.tracks(name, split) for name in seqs}
        for r in rows[:: max(1, len(rows) // 200)]:
            assert all(os.path.exists(p) for p in r["sensors"].values())
            assert (r["type"] == "none") == (not r["targets"]) == (r["track"] is None)
            if r["targets"]:
                assert not m3ot.at_border(r["targets"][0])
                assert cache[r["sequence"]][r["frame"]][r["track"]] == r["targets"][0]
                assert r["track"] in cache[r["sequence"]][r["frame"] + m3ot.FOLLOW]
    assert m3ot.sequences("val") == ["1-08", "2-08"] and m3ot.sequences("test") == ["1-03", "2-03"]
    assert counts["train"] > counts["val"] > 0 and counts["test"] > 0


def test_question_is_single_target_and_clear_of_the_border():
    boxes = [[100, 100, 120, 130], [300, 200, 320, 230], [500, 400, 520, 430], [0, 250, 15, 270]]
    for seed in range(20):
        kind, expr, target = m3ot.question(boxes, 640, 512, random.Random(seed))
        assert kind in m3ot.SINGLE and "vehicle" in expr
        assert target in boxes and target[0] > m3ot.BORDER
    assert m3ot.question([], 640, 512, random.Random(0)) is None
