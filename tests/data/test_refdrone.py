import os

import pytest

from skyground_vla import data
from skyground_vla.data import refdrone

pytestmark = pytest.mark.data

# Expressions (no-target expressions) per official split, from the annotation files.
OFFICIAL = {"train": (13022, 683), "val": (1428, 7), "test": (3432, 156)}


@pytest.fixture(scope="module")
def splits():
    return {s: data.load("refdrone", s) for s in refdrone.SPLITS}


def test_official_counts(splits):
    for name in ("val", "test"):
        n, no_target = OFFICIAL[name]
        assert len(splits[name]) == n
        assert sum(not s["targets"] for s in splits[name]) == no_target
    n, no_target = OFFICIAL["train"]
    assert len(splits["train"]) + len(splits["dev"]) == n
    assert sum(not s["targets"] for s in splits["train"] + splits["dev"]) == no_target


def test_dev_is_whole_sequences_and_a_tenth_of_train_images(splits):
    train = {s["file_name"] for s in splits["train"]}
    dev = {s["file_name"] for s in splits["dev"]}
    assert not {refdrone.sequence(f) for f in train} & {refdrone.sequence(f) for f in dev}
    assert len(dev) >= 0.1 * len(train | dev)


def test_dev_list_matches_its_seed(splits):
    files = [s["file_name"] for s in splits["train"] + splits["dev"]]
    with open(refdrone.DEV_LIST) as f:
        assert f.read().split() == refdrone.dev_images(files)


def test_no_image_in_two_splits(splits):
    files = {name: {s["file_name"] for s in samples} for name, samples in splits.items()}
    names = list(files)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not files[a] & files[b], (a, b)


def test_schema(splits):
    for name, samples in splits.items():
        for s in samples:
            assert s["dataset"] == "refdrone" and s["split"] == name
            assert set(s["sensors"]) == {"rgb"}
            # val's 7 no-target expressions have empty captions in the official file
            assert s["expr"] or (name == "val" and not s["targets"])
            for x1, y1, x2, y2 in s["targets"]:
                assert 0 <= x1 < x2 <= s["width"] and 0 <= y1 < y2 <= s["height"]


def test_images_exist(splits):
    for samples in splits.values():
        for path in {s["sensors"]["rgb"] for s in samples}:
            assert os.path.exists(path), path
