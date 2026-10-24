import random

import pytest

from skyground_vla.data import dvref


def obj(cls, x, y, w=40, h=20):
    return {"class": cls, "box": [x, y, x + w, y + h]}


def exprs(cands, kind):
    return {e: t for e, t in cands[kind]}


def test_unique_all_and_absent_classes():
    c = dvref.candidates([obj("bus", 300, 200), obj("truck", 50, 50), obj("truck", 500, 400), obj("truck", 300, 450)])
    assert exprs(c, "unique") == {"the bus": [[300, 200, 340, 220]]}
    assert exprs(c, "all")["all the trucks"] == [[50, 50, 90, 70], [500, 400, 540, 420], [300, 450, 340, 470]]
    assert {"the car", "the van", "the freight car"} <= set(exprs(c, "none"))


def test_regions_need_every_object_clear_of_the_line():
    left, right = obj("van", 50, 100), obj("van", 500, 100)
    c = dvref.candidates([left, right])
    assert exprs(c, "region")["the van on the left side"] == [left["box"]]
    assert exprs(c, "none")["the van at the bottom"] == []
    # one van near the vertical half line: no left / right region expressions for vans
    c = dvref.candidates([left, obj("van", 305, 100)])
    assert not any("left" in e or "right" in e for e in exprs(c, "region"))


def test_extremes_need_a_margin():
    c = dvref.candidates([obj("car", 100, 100), obj("car", 300, 300), obj("car", 500, 200)])
    assert exprs(c, "extreme")["the leftmost car"] == [[100, 100, 140, 120]]
    c = dvref.candidates([obj("car", 100, 100), obj("car", 105, 300), obj("car", 500, 200)])
    assert "the leftmost car" not in exprs(c, "extreme")


def test_smallest_skips_vehicles_cut_by_the_edge():
    edge, big = obj("car", 0, 100, 10, 10), obj("car", 300, 300, 80, 40)
    c = exprs(dvref.candidates([edge, big, obj("car", 400, 200)]), "extreme")
    assert "the smallest car" not in c
    assert c["the largest car"] == [big["box"]]


def test_size_uses_the_true_area_not_the_box():
    diagonal = {"class": "car", "box": [100, 100, 150, 150], "area": 1000}  # box 2,500 px
    straight = {"class": "car", "box": [300, 300, 340, 340], "area": 1600}  # box 1,600 px
    small = {"class": "car", "box": [500, 200, 520, 230], "area": 600}
    c = exprs(dvref.candidates([diagonal, straight, small]), "extreme")
    assert c["the largest car"] == [straight["box"]]


def test_relation_to_a_unique_landmark():
    bus = obj("bus", 300, 250)
    near, far = obj("car", 350, 250), obj("car", 50, 50)
    assert exprs(dvref.candidates([bus, near, far]), "relation") == {"the car closest to the bus": [near["box"]]}
    tie = obj("car", 250, 250)  # as close as `near`
    assert "the car closest to the bus" not in exprs(dvref.candidates([bus, near, tie]), "relation")


def test_sample_is_seeded_and_bounded():
    objects = [obj("bus", 300, 200), obj("truck", 50, 50), obj("truck", 500, 400), obj("car", 100, 300)]
    cands = dvref.candidates(objects)
    a, b = dvref.sample(cands, random.Random("x")), dvref.sample(cands, random.Random("x"))
    assert a == b
    assert sum(kind != "none" for kind, _, _ in a) <= dvref.PER_PAIR
    assert len({kind for kind, _, _ in a}) == len(a)


@pytest.mark.data
def test_generated_splits_are_consistent():
    for split in dvref.SPLITS:
        rows = dvref.load(split)
        assert rows
        seen = {}
        for r in rows:
            assert r["sensors"].keys() == {"rgb", "tir"}
            assert len(r["targets"]) <= dvref.MAX_TARGETS
            assert (r["type"] == "none") == (not r["targets"])
            for x1, y1, x2, y2 in r["targets"]:
                assert 0 <= x1 < x2 <= r["width"] and 0 <= y1 < y2 <= r["height"]
            key = (r["id"].rsplit("/", 1)[0], r["expr"])
            assert seen.setdefault(key, r["targets"]) == r["targets"]
