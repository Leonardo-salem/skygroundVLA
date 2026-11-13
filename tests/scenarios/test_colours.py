import numpy as np

from skyground_vla.scenarios import colours


def patch(rgb, n=50):
    return np.tile(np.array(rgb, dtype=np.uint8), (n, 1))


def test_basic_colours():
    assert colours.name(patch((200, 30, 30))) == "red"
    assert colours.name(patch((30, 60, 200))) == "blue"
    assert colours.name(patch((240, 240, 240))) == "white"
    assert colours.name(patch((20, 20, 25))) == "black"
    assert colours.name(patch((120, 120, 125))) == "grey"
    assert colours.name(patch((230, 210, 40))) == "yellow"


def test_crimson_is_red():
    assert colours.name(patch((190, 20, 60))) == "red"


def test_red_car_with_a_white_roof_is_red():
    body = patch((190, 25, 45), 60)
    roof = patch((235, 235, 240), 40)
    assert colours.name(np.vstack([body, roof])) == "red"


def test_shadow_on_a_white_car_stays_white():
    paint = patch((235, 235, 240), 70)
    shadow = patch((40, 40, 45), 30)
    assert colours.name(np.vstack([paint, shadow])) == "white"


def test_clear_names_only_clear_cut_colours():
    red = colours.features(np.vstack([patch((190, 25, 45), 60), patch((235, 235, 240), 40)]))
    navy = colours.features(patch((20, 40, 110)))
    white = colours.features(patch((240, 240, 245)))
    silver_blue = colours.features(patch((130, 150, 175)))
    assert colours.clear(red) == "red"
    assert colours.clear(navy) == "blue"
    assert colours.clear(white) == "white"
    assert colours.clear(silver_blue) is None
