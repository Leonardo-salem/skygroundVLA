import pytest

from skyground_vla.data import dronevehicle as dv

POLYGON = "<polygon><x1>{}</x1><y1>{}</y1><x2>{}</x2><y2>{}</y2><x3>{}</x3><y3>{}</y3><x4>{}</x4><y4>{}</y4></polygon>"


def _label(tmp_path, *objects):
    path = tmp_path / "label.xml"
    path.write_text(
        "<annotation>" + "".join(f"<object><name>{n}</name>{shape}</object>" for n, shape in objects) + "</annotation>"
    )
    return str(path)


def test_polygon_and_bndbox_become_cropped_axis_aligned_boxes(tmp_path):
    path = _label(
        tmp_path,
        ("car", POLYGON.format(133, 532, 160, 532, 165, 461, 134, 459)),
        ("feright_car", "<bndbox><xmin>200</xmin><ymin>300</ymin><xmax>260</xmax><ymax>330</ymax></bndbox>"),
    )
    objects, complete = dv.read_label(path)
    assert complete
    assert objects == [
        {"class": "car", "box": [33.0, 359.0, 65.0, 432.0], "area": 2091.0},
        {"class": "freight car", "box": [100.0, 200.0, 160.0, 230.0], "area": 1800.0},
    ]


def test_boxes_are_clipped_to_the_crop_and_border_objects_dropped(tmp_path):
    path = _label(
        tmp_path,
        ("bus", POLYGON.format(80, 150, 140, 150, 140, 190, 80, 190)),  # half in the left border
        ("van", POLYGON.format(10, 10, 90, 10, 90, 60, 10, 60)),  # entirely in the border
    )
    objects, complete = dv.read_label(path)
    assert complete
    assert objects == [{"class": "bus", "box": [0, 50.0, 40.0, 90.0], "area": 2400.0}]


@pytest.mark.parametrize("bad", [("car", "<point><x>350</x><y>504</y></point>"), ("*", POLYGON.format(*[200] * 8))])
def test_points_and_unknown_classes_mark_the_label_incomplete(tmp_path, bad):
    objects, complete = dv.read_label(
        _label(tmp_path, ("truck", POLYGON.format(200, 200, 260, 200, 260, 240, 200, 240)), bad)
    )
    assert not complete
    assert [o["class"] for o in objects] == ["truck"]


def test_illumination_groups():
    assert [dv.illumination(b) for b in (5, 39.9, 40, 99.9, 100, 160)] == ["night"] * 2 + ["lit night"] * 2 + [
        "day"
    ] * 2


@pytest.mark.data
def test_manifest_counts_and_files():
    import os

    from skyground_vla.data import ROOT

    counts = {s: len(dv.pairs(s)) for s in dv.SPLITS}
    with open(dv.EXCLUDED) as f:
        excluded = len(f.read().splitlines())
    assert counts == {"train": 17953, "val": 1454, "test": 8923}
    assert sum(counts.values()) + excluded == 28439
    for p in dv.pairs("val")[:50]:
        assert os.path.exists(os.path.join(ROOT, p["rgb"])) and os.path.exists(os.path.join(ROOT, p["tir"]))


def test_area_is_the_polygons_not_the_boxs(tmp_path):
    # a 20 x 50 car turned 45 degrees: its box is ~49 x 49 (2,450 px) but the car is 1,000 px
    poly = POLYGON.format(200, 217.7, 214.1, 203.5, 249.5, 238.9, 235.4, 253.0)
    [o], _ = dv.read_label(_label(tmp_path, ("car", poly)))
    assert o["area"] == pytest.approx(1000, rel=0.01)
    assert (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]) > 2000
