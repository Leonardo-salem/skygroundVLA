import pytest

from skyground_vla.agents import direct


def test_parse_json_and_plain_answers():
    assert direct.parse('{"action": "forward"}') == "forward"
    assert direct.parse('Sure: {"action": "Yaw_left"} because') == "yaw_left"
    assert direct.parse("I will go left.") == "left"
    assert direct.parse('{"action": "fly"}') is None
    assert direct.parse("left or right") is None


def test_step_target_turns_with_the_heading():
    x, y, z, yaw = direct.step_target("forward", 0, 0, -40, 90)  # facing east
    assert (x, y, z, yaw) == pytest.approx((0, 3, -40, 90))
    x, y, z, yaw = direct.step_target("right", 0, 0, -40, 0)  # facing north, right is east
    assert (x, y) == pytest.approx((0, 3))
    assert direct.step_target("down", 0, 0, -40, 0)[2] == pytest.approx(-37)
    assert direct.step_target("yaw_left", 0, 0, -40, 0)[3] == pytest.approx(-30)


def test_prompt_lists_recent_actions():
    assert "none" in direct.prompt("Fly to the red car.", [])
    assert "up, left" in direct.prompt("x", ["forward"] * 4 + ["up", "left"])
