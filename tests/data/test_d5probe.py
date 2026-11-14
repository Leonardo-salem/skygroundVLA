import os

import pytest

from skyground_vla.data import d5probe


@pytest.mark.data
def test_probe_samples_follow_the_schema():
    rows = d5probe.load("val")
    assert len(rows) == 200
    for r in rows:
        assert r["dataset"] == "d5probe" and len(r["targets"]) == 1
        assert os.path.exists(r["sensors"]["rgb"]) and os.path.exists(r["sensors"]["tir"])
        x1, y1, x2, y2 = r["targets"][0]
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 512
    assert {r["light"] for r in rows} == {"day", "low"}
