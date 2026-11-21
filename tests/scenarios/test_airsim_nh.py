import math

from skyground_vla.scenarios import airsim_nh as nh


def car(name, x, y, colour, strong=0.6, hue=342.0, s=0.5, v=0.7, visible=True):
    return {
        "name": name,
        "x": x,
        "y": y,
        "z": 0.0,
        "colour": colour,
        "strong": strong,
        "hue": hue,
        "s": s,
        "v": v,
        "visible": visible,
    }


RED = dict(strong=0.6, hue=342.0, s=0.5, v=0.7)
WHITE = dict(strong=0.05, hue=None, s=0.08, v=0.8)


def test_unique_colour_needs_no_extreme():
    target = car("a", 0, 0, "red", **RED)
    others = [car("b", 5, 5, "white", **WHITE)]
    assert nh.expression(target, (0, 0), [target] + others) == "the red car"


def test_rival_of_the_same_colour_adds_an_extreme():
    target = car("a", 10, 0, "red", **RED)  # 10 m north of the rival: higher in the image
    rival = car("b", 0, 0, "red", **RED)
    assert nh.expression(target, (0, 0), [target, rival]) == "the topmost red car"


def test_no_sentence_when_the_extreme_is_too_close():
    target = car("a", 1, 1, "red", **RED)
    rival = car("b", 0, 0, "red", **RED)
    assert nh.expression(target, (0, 0), [target, rival]) is None


def test_out_of_view_target_gets_no_sentence():
    target = car("a", 100, 0, "red", **RED)
    assert nh.expression(target, (0, 0), [target]) is None


def test_success_rule():
    assert nh.success((0, 0, -4), (0, 0, 0), True, False, 60)
    assert not nh.success((0, 0, -6), (0, 0, 0), True, False, 60)
    assert not nh.success((0, 0, -4), (0, 0, 0), False, False, 60)
    assert not nh.success((0, 0, -4), (0, 0, 0), True, True, 60)
    assert not nh.success((0, 0, -4), (0, 0, 0), True, False, nh.TIME_LIMIT_S + 1)


def test_episodes_follow_the_plan():
    inv = nh.load_inventory()
    for split in ("val", "test"):
        eps = nh.episodes(inv, split)
        assert len(eps) == 4 * nh.PER_TASK[split]
        assert len({e["id"] for e in eps}) == len(eps)
        for e in eps:
            assert nh.in_split(e["start"][1], split)
            target = (e["target"]["x"], e["target"]["y"])
            assert nh.in_split(target[1], split)
            visible = nh.in_view(tuple(e["start"]), target)
            assert visible if e["task"] in ("approach", "track") else not visible
            if "drive" in e["target"]:
                assert nh.in_split(e["target"]["drive"]["stop"][1], split)
    assert nh.episodes(inv, "test") == nh.episodes(inv, "test")  # seeded


def test_val_and_test_parked_targets_differ():
    inv = nh.load_inventory()
    names = {s: {e["target"].get("name") for e in nh.episodes(inv, s)} - {None} for s in ("val", "test")}
    assert not names["val"] & names["test"]
    assert all(math.isfinite(e["target"]["z"]) for e in nh.episodes(inv, "test"))


def test_image_expression():
    target = [100, 50, 120, 70]
    assert nh.image_expression("red", target, [], 10) == "the red car"
    assert nh.image_expression("red", target, [[100, 200, 120, 220]], 10) == "the topmost red car"
    assert nh.image_expression("red", target, [[105, 52, 125, 72]], 10) is None


def test_val_and_test_episodes_regenerate_unchanged():
    # the files are the generator's candidates kept by scripts/d5_episodes.py: a change to the generator that
    # changes them would change D5's suite
    import json
    import os

    inv = nh.load_inventory()
    folder = os.path.dirname(nh.__file__)
    for split in ("val", "test"):
        candidates = {e["id"]: e for e in nh.episodes(inv, split, per_task=6 * nh.PER_TASK[split])}
        for line in open(os.path.join(folder, f"airsim_nh_{split}.jsonl")):
            e = json.loads(line)
            assert candidates[e["id"]] == e


def test_train_episodes_come_from_the_west_without_excluded_targets():
    inv = nh.load_inventory()
    eps = nh.episodes(inv, "train", per_task=200, exclude=("Car_139", "Car_30"))
    assert len(eps) == 800
    assert all(e["target"]["y"] < nh.SPLIT_Y for e in eps)
    assert not {e["target"].get("name") for e in eps} & {"Car_139", "Car_30"}
    assert {e["id"] for e in eps}.isdisjoint({e["id"] for e in nh.episodes(inv, "val")})


def test_train_candidates_interleave_the_tasks_away_from_val_and_test():
    inv = nh.load_inventory()
    eps = nh.train_candidates(inv, seed=3, per_task=20)
    assert [e["task"] for e in eps[:8]] == list(nh.TASKS) * 2
    assert all(nh.in_split(e["start"][1], "train") for e in eps)
    import json
    import os

    path = os.path.join(os.path.dirname(nh.__file__), "airsim_nh_val.jsonl")
    val = {json.loads(line)["target"].get("name") for line in open(path)}
    assert not {e["target"].get("name") for e in eps} & (val - {None})
    assert nh.train_candidates(inv, seed=3, per_task=20) == eps
