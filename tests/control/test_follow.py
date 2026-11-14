import math

import pytest

from skyground_vla.control import follow, search

W, H = 640, 512


def box_at(cx, cy, size=20):
    return [cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2]


def test_centred_box_has_no_offset():
    assert follow.offset(box_at(320, 256), W, H) == (0, 0)


def test_ground_offset_maps_image_to_body_axes():
    # right edge of the image at 40 m: 40 m to the right (90 degrees across)
    fwd, right = follow.ground_offset(box_at(640, 256, 0), W, H, 40)
    assert right == pytest.approx(40) and fwd == pytest.approx(0)
    # top edge: 32 m forward (512 / 640 of 40 m)
    fwd, right = follow.ground_offset(box_at(320, 0, 0), W, H, 40)
    assert fwd == pytest.approx(32) and right == pytest.approx(0)


def test_command_moves_towards_the_box_and_caps_speed():
    vf, vr, vd = follow.command(box_at(600, 100), W, H, 40)
    assert vf > 0 and vr > 0 and vd == 0
    assert (vf**2 + vr**2) ** 0.5 == pytest.approx(follow.MAX_SPEED)


def test_descends_only_when_centred_and_not_below_the_floor():
    assert follow.command(box_at(330, 260), W, H, 20)[2] > 0
    assert follow.command(box_at(500, 260), W, H, 20)[2] == 0
    assert follow.command(box_at(320, 256), W, H, follow.FINISH_HEIGHT)[2] == 0


def test_finished_needs_a_run_of_settled_frames():
    settled = follow.settled(box_at(322, 258), W, H, follow.FINISH_HEIGHT)
    assert settled
    assert not follow.finished([True] * (follow.HOLD_FRAMES - 1))
    assert follow.finished([False] + [True] * follow.HOLD_FRAMES)
    assert not follow.finished([True] * follow.HOLD_FRAMES + [False])


def test_spiral_turns_right_and_grows():
    pts = search.spiral((0, 0), 10, 4)
    assert pts == [(10, 0), (10, 10), (-10, 10), (-10, -10)]


def _quaternion(pitch=0.0, yaw=0.0):
    # AirSim's to_quaternion(pitch, 0, yaw) in degrees
    p, y = math.radians(pitch) / 2, math.radians(yaw) / 2
    return (math.cos(p) * math.cos(y), -math.sin(p) * math.sin(y), math.sin(p) * math.cos(y), math.cos(p) * math.sin(y))


def test_ground_offset_undoes_the_tilt():
    # measured in AirSim: a car 8 m behind a drone 40 m up shows at y 321; pitched 24.6 degrees nose up to fly
    # backwards, the same car shows at y 485
    level = follow.ground_offset(box_at(320, 321.5, 0), W, H, 40)
    tilted = follow.ground_offset(box_at(320, 485, 0), W, H, 40, _quaternion(pitch=24.6))
    assert level[0] == pytest.approx(-8.2, abs=0.1)
    assert tilted[0] == pytest.approx(level[0], abs=0.5) and tilted[1] == pytest.approx(0)


def test_ground_offset_is_in_the_heading_frame():
    box = box_at(500, 100, 0)
    level = follow.ground_offset(box, W, H, 30)
    turned = follow.ground_offset(box, W, H, 30, _quaternion(yaw=90))
    assert turned == pytest.approx(level)


def test_ramp_limits_the_change_of_command():
    dt = 0.1
    step = follow.ramp((0.0, 0.0, 0.0), (5.0, 0.0, 0.0), dt)
    assert step == pytest.approx((follow.ACCEL * dt, 0.0, 0.0))
    assert follow.ramp((1.0, 1.0, 0.0), (1.0, 1.0, 0.0), dt) == (1.0, 1.0, 0.0)
