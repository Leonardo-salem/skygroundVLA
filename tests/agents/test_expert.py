import pytest

from skyground_vla.agents import expert


def drone(n=0.0, e=0.0, height=40.0, yaw=0.0, vn=0.0, ve=0.0, **kw):
    return {"n": n, "e": e, "height": height, "yaw": yaw, "vn": vn, "ve": ve, **kw}


def test_heading_frame_turns_with_the_yaw():
    assert expert.heading_frame(10.0, 0.0, 0.0) == pytest.approx((10.0, 0.0))
    assert expert.heading_frame(0.0, 10.0, 90.0) == pytest.approx((10.0, 0.0), abs=1e-9)
    assert expert.heading_frame(10.0, 0.0, 90.0) == pytest.approx((0.0, -10.0), abs=1e-9)


def test_stop_point_adds_the_lag_and_the_braking_of_the_command():
    assert expert.stop_point(drone()) == (0.0, 0.0)
    # 2 m/s now, commanded 5 m/s: 0.7 s at 2 m/s, then the command's ramp down from 5 m/s
    n, e = expert.stop_point(drone(vn=2.0, cn=5.0, ce=0.0), accel=2.5, lag=0.7)
    assert (n, e) == pytest.approx((1.4 + 5.0 * 5.0 / 5.0, 0.0))


def test_flies_along_the_larger_offset_towards_a_visible_target():
    assert expert.word(drone(), (20.0, 5.0), True, 40.0) == "forward"
    assert expert.word(drone(), (-20.0, 5.0), True, 40.0) == "back"
    assert expert.word(drone(), (5.0, 20.0), True, 40.0) == "right"
    assert expert.word(drone(), (5.0, -20.0), True, 40.0) == "left"
    # facing east, a target to the north is on the left
    assert expert.word(drone(yaw=90.0), (20.0, 0.0), True, 40.0) == "left"


def test_descends_over_the_target_and_finishes_low():
    assert expert.word(drone(), (1.0, 1.0), True, 40.0) == "down"
    assert expert.word(drone(height=4.0), (1.0, 1.0), True, 40.0) == "finished"
    assert expert.word(drone(height=4.0), (3.0, 0.0), True, 40.0) == "forward"


def test_brakes_before_reaching_the_target_when_fast():
    # at 5 m/s braking now stops 8.5 m on (0.7 s lag, then the ramp down): a target 4 m ahead would be passed by
    # 4.5 m, more than half a step (4 m at 40 m), so it reverses
    assert expert.word(drone(vn=5.0, cn=5.0, ce=0.0), (4.0, 0.0), True, 40.0) == "back"
    # 8 m ahead at 5 m/s: braking now ends within half a step
    assert expert.word(drone(vn=5.0, cn=5.0, ce=0.0), (8.0, 0.0), True, 40.0) == "down"
    # 20 m ahead: keep going
    assert expert.word(drone(vn=5.0, cn=5.0, ce=0.0), (20.0, 0.0), True, 40.0) == "forward"


def test_search_climbs_first_then_heads_for_the_waypoint():
    assert expert.word(drone(height=20.0), (50.0, 0.0), False, 40.0) == "up"
    assert expert.word(drone(), (50.0, 0.0), False, 40.0) == "forward"
    assert expert.word(drone(), (7.5, 0.0), False, 40.0) is None
    # moving fast past a waypoint does not swing around it
    assert expert.word(drone(vn=5.0, cn=5.0, ce=0.0), (6.0, 0.0), False, 40.0) is None


def test_velocity_labels():
    # far: full speed for the height, towards the target
    assert expert.velocity(drone(), (20.0, 0.0), True, 40.0) == (8.0, 0.0, 0.0, 0.0)
    # near: proportional, and descending once within tolerance
    assert expert.velocity(drone(), (2.0, 0.0), True, 40.0) == (1.0, 0.0, 4.0, 0.0)
    # low over the target: no descent below the finish height
    assert expert.velocity(drone(height=4.0), (0.0, 0.0), True, 40.0) == (0.0, 0.0, 0.0, 0.0)
    # search: full speed to the waypoint; climb first when low
    assert expert.velocity(drone(), (0.0, -50.0), False, 40.0) == (0.0, -8.0, 0.0, 0.0)
    assert expert.velocity(drone(height=20.0), (0.0, -50.0), False, 40.0) == (0.0, 0.0, -4.0, 0.0)


def test_seen_needs_a_share_of_a_whole_car():
    whole, frame = 1200.0, 640 * 512
    assert expert.seen(400, 30.0, whole, frame)
    assert not expert.seen(300, 30.0, whole, frame)
    assert expert.seen(150, 60.0, whole, frame)  # a quarter of the pixels from twice as high
    assert not expert.seen(0, 30.0, whole, frame)
    # very low, the car is bigger than the cap: a twentieth of the frame is enough
    assert expert.seen(int(0.3 * frame / 20) + 1, 3.0, whole, frame)


def test_in_reach():
    assert expert.in_reach(drone(), (60.0, 0.0, 0.0))
    assert not expert.in_reach(drone(), (80.0, 0.0, 0.0))
    assert not expert.in_reach(drone(height=10.0), (25.0, 0.0, 0.0))


def test_follows_a_driving_target_at_height_without_descending():
    car = (5.0, 0.0)  # driving north at 5 m/s
    # right above it: keep pace, never descend
    assert expert.word(drone(), (0.0, 0.0), True, 40.0, car) == "forward"
    # well ahead of it: stop and let it come
    assert expert.word(drone(), (-10.0, 0.0), True, 40.0, car) == "stop"
    # well to its left: catching up sideways matters more than keeping pace
    assert expert.word(drone(), (0.0, 14.0), True, 40.0, car) == "right"
    # labels follow the car's velocity and hold the height
    assert expert.velocity(drone(), (0.0, 0.0), True, 40.0, car) == (5.0, 0.0, 0.0, 0.0)
    # once it stands still, the usual descent
    assert expert.word(drone(), (0.5, 0.0), True, 40.0, (0.0, 0.0)) == "down"


def test_stop_holds_position_and_height():
    from skyground_vla.control import actions

    assert actions.setpoint("stop", 40.0) == (0.0, 0.0, 0.0, 0.0)
    assert "stop" in actions.WORDS
