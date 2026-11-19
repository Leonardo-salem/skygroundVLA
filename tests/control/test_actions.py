import pytest

from skyground_vla.control import actions


def test_speeds_scale_with_height_within_bounds():
    assert actions.speeds(40.0) == (8.0, 4.0)
    assert actions.speeds(16.0) == pytest.approx((3.2, 4.0))
    assert actions.speeds(8.0) == pytest.approx((1.6, 2.0))
    assert actions.speeds(2.0) == (actions.MIN_SPEED, actions.MIN_CLIMB)
    assert actions.speeds(100.0) == (actions.MAX_SPEED, actions.MAX_CLIMB)


def test_setpoint_of_each_word():
    assert actions.setpoint("forward", 40.0) == (8.0, 0.0, 0.0, 0.0)
    assert actions.setpoint("back", 40.0) == (-8.0, 0.0, 0.0, 0.0)
    assert actions.setpoint("right", 10.0) == (0.0, 2.0, 0.0, 0.0)
    assert actions.setpoint("left", 10.0) == (0.0, -2.0, 0.0, 0.0)
    assert actions.setpoint("down", 40.0) == (0.0, 0.0, 4.0, 0.0)
    assert actions.setpoint("up", 40.0) == (0.0, 0.0, -4.0, 0.0)
    assert actions.setpoint("yaw_right", 40.0) == (0.0, 0.0, 0.0, actions.TURN_RATE)
    assert actions.setpoint("yaw_left", 40.0) == (0.0, 0.0, 0.0, -actions.TURN_RATE)
    assert actions.setpoint("finished", 40.0) == (0.0, 0.0, 0.0, 0.0)
    assert actions.setpoint("nonsense", 40.0) == (0.0, 0.0, 0.0, 0.0)


def test_down_stops_at_the_floor_and_up_at_the_ceiling():
    assert actions.setpoint("down", actions.FLOOR + 0.4)[2] == pytest.approx(0.4)
    assert actions.setpoint("down", actions.FLOOR - 1.0)[2] == 0.0
    assert actions.setpoint("up", actions.CEILING - 0.5)[2] == pytest.approx(-0.5)
    assert actions.setpoint("up", actions.CEILING + 1.0)[2] == 0.0


def test_quantize_to_the_label_grid():
    assert actions.quantize((1.26, -0.24, 2.9, 14.0)) == (1.5, 0.0, 3.0, 10.0)
    assert actions.quantize((-4.76, 0.74, -0.26, -26.0)) == (-5.0, 0.5, -0.5, -30.0)


def test_ramp_limits_horizontal_and_vertical_change_separately():
    # braking from 5 m/s while starting to descend: the descent does not take from the braking
    v = actions.ramp((5.0, 0.0, 0.0), (0.0, 0.0, 3.0), 0.1)
    assert v == pytest.approx((5.0 - actions.ACCEL * 0.1, 0.0, actions.ACCEL * 0.1))
    assert actions.ramp((1.0, 1.0, 1.0), (1.0, 1.0, 1.0), 0.1) == (1.0, 1.0, 1.0)
    assert actions.ramp((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), 0.1) == pytest.approx((0.1, 0.0, 0.0))
