"""D5's modular agent (#112), Level 2 "find, confirm, follow" in simulation: the grounding model finds the target
from the sentence, a confidence threshold decides whether to act alone or ask the operator, the tracker keeps the
target in view, and the follow controller centres it and descends until finished. Before its first lock the drone
flies a search spiral and asks every ASK_EVERY simulated seconds; once the tracker has lost a target the drone
instead goes over the point where it last saw it, climbs back to the search height to see more, and asks again
(resuming the first spiral would carry it away from a target it has already found). A target found at the edge of the
frame is not tracked (a tracker clings to the edge): the drone flies to the point on the ground under it and asks
again there. A drone that has reached such a point and still finds nothing searches in a new spiral around it. While
following, the
model is asked again as the drone passes REFRESH_AT heights: an answer that still covers the tracked box re-seeds the
tracker with the whole car (the tracker's box keeps its first size while the car grows in the picture, and ends on a
part of it).

The loop runs at CONTROL_HZ in simulated time. The simulator is paused while the grounding model and the operator
answer (as in D4: the rule of #100), so an answer costs wall time, not flight time, and the operator judges the
moment the model saw. The operator is simulated from ground truth: it
confirms a box whose centre lies on the target and rejects any other; every question to it is counted. In the
autonomous mode every answer is acted on.
"""

import math
import time

from skyground_vla.control import follow, search, tracker

CONTROL_HZ = 10.0
ASK_EVERY = 2.0  # simulated seconds between questions while searching
SEARCH_SPEED = 5.0  # m/s
SEARCH_STEP = 60.0  # metres per spiral leg unit: a little under the 64 m the camera covers north-south at 40 m
SEARCH_LEGS = 16
EDGE = 4  # pixels: a box closer than this to the frame's edge is flown to, not tracked
REFRESH_AT = (20.0, 10.0)  # metres above the ground


def decide(answer: dict | None, threshold: float, operator: bool, on_target) -> tuple[bool, bool]:
    """(lock, asked): whether to lock onto the answer's box, and whether the operator was asked. An answer locks
    when it is one box and either its confidence reaches the threshold, or the operator (if there is one) confirms
    it; on_target(box) is the operator's judgement."""
    if not answer or not answer.get("pred") or len(answer["pred"]) != 1:
        return False, False
    if answer["conf"] >= threshold or not operator:
        return True, False
    return bool(on_target(answer["pred"][0])), True


def _ground_point(box, width, height, altitude, attitude, position) -> tuple[float, float]:
    """The (north, east) point on the ground under the box centre."""
    fwd, right = follow.ground_offset(box, width, height, altitude, attitude)
    w, x, y, z = attitude
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return (
        position.x_val + fwd * math.cos(yaw) - right * math.sin(yaw),
        position.y_val + fwd * math.sin(yaw) + right * math.cos(yaw),
    )


def _heading_velocity(state) -> tuple[float, float, float]:
    """The drone's velocity (forward, right, down) in its heading frame."""
    v, q = state.linear_velocity, state.orientation
    yaw = math.atan2(2 * (q.w_val * q.z_val + q.x_val * q.y_val), 1 - 2 * (q.y_val**2 + q.z_val**2))
    return (
        v.x_val * math.cos(yaw) + v.y_val * math.sin(yaw),
        -v.x_val * math.sin(yaw) + v.y_val * math.cos(yaw),
        v.z_val,
    )


def fly(
    client,
    episode: dict,
    ground,
    threshold: float,
    operator: bool,
    on_target,
    frames,
    time_limit: float,
    log=None,
    trace=None,
) -> dict:
    """Fly one episode already set up in the simulator. ground(frames, expr) -> {"pred", "conf", "seconds"};
    frames() -> {"rgb", "tir", ...} the downward camera now; on_target(box) -> bool, the operator; log(event) gets
    each question and loss, trace(t, frames, box) every control step (box: the tracked box or None). Returns the
    episode's record: whether it declared finished, its counts and timings."""
    from skyground_vla.scenarios import airsim_nh as nh
    from skyground_vla.sim import airsim as sim

    ground_z = episode["target"]["z"]
    start = sim.pose(client)["t"]
    waypoints = search.spiral(tuple(episode["start"]), SEARCH_STEP, SEARCH_LEGS)
    next_wp, last_ask, trk, history, hold, velocity = 0, -1e9, None, [], None, (0.0, 0.0, 0.0)
    refresh, last_seen = list(REFRESH_AT), None
    rec = {
        "finished": False,
        "model_calls": 0,
        "operator_asks": 0,
        "locks": 0,
        "lost": 0,
        "model_s": [],
        "first_lock_s": None,
    }
    t = 0.0
    while t < time_limit:
        t = sim.pose(client)["t"] - start
        nh.move_target(client, episode, t)
        f = frames()
        box = None
        state = client.getMultirotorState().kinematics_estimated
        altitude = ground_z - state.position.z_val
        q = state.orientation
        attitude = (q.w_val, q.x_val, q.y_val, q.z_val)
        if trk is None:
            if t - last_ask >= ASK_EVERY:
                last_ask = t
                # the operator judges the same moment the model saw: the simulator stays paused until both answered
                client.simPause(True)
                answer = ground(f, episode["expr"])
                lock, asked = decide(answer, threshold, operator, on_target)
                client.simPause(False)
                rec["model_calls"] += 1
                rec["model_s"].append(answer["seconds"])
                rec["operator_asks"] += asked
                w, h = f["rgb"].size
                here = (state.position.x_val, state.position.y_val)
                if lock and tracker.at_edge(answer["pred"][0], w, h, EDGE):
                    lock = False
                    hold = _ground_point(answer["pred"][0], w, h, altitude, attitude, state.position)
                    if log:
                        log({"t": round(t, 2), "event": "edge", "pred": answer["pred"], "to": list(hold)})
                elif not lock and hold is not None and math.dist(here, hold) < 3:
                    waypoints, next_wp, hold = search.spiral(hold, SEARCH_STEP, SEARCH_LEGS), 0, None
                if lock:
                    box = answer["pred"][0]
                    trk = tracker.start(f["rgb"], box)
                    rec["locks"] += 1
                    rec["first_lock_s"] = rec["first_lock_s"] if rec["first_lock_s"] is not None else round(t, 2)
                    # no braking to a hover: a hard stop tilts the drone and the picture jumps off the tracker; the
                    # follow commands start from the current velocity and change gently
                    history, velocity = [], _heading_velocity(state)
                if log:
                    log(
                        {
                            "t": round(t, 2),
                            "event": "ask",
                            "pred": answer.get("pred"),
                            "conf": answer.get("conf"),
                            "lock": lock,
                            "asked": asked,
                        }
                    )
            if trk is None and hold is not None:
                client.moveToPositionAsync(hold[0], hold[1], ground_z - episode["height"], SEARCH_SPEED)
            elif trk is None and next_wp < len(waypoints):
                x, y = waypoints[next_wp]
                p = state.position
                if abs(p.x_val - x) < 3 and abs(p.y_val - y) < 3:
                    next_wp += 1
                else:
                    client.moveToPositionAsync(x, y, ground_z - episode["height"], SEARCH_SPEED)
        else:
            box = tracker.step(trk, f["rgb"])
            if box is None:
                trk, last_ask = None, -1e9
                rec["lost"] += 1
                hold = last_seen or (state.position.x_val, state.position.y_val)
                client.hoverAsync()
                if log:
                    log({"t": round(t, 2), "event": "lost"})
            else:
                w, h = f["rgb"].size
                if refresh and altitude < refresh[0]:
                    refresh.pop(0)
                    client.simPause(True)
                    answer = ground(f, episode["expr"])
                    client.simPause(False)
                    rec["model_calls"] += 1
                    rec["model_s"].append(answer["seconds"])
                    pred = answer.get("pred") or []
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    same = len(pred) == 1 and pred[0][0] <= cx <= pred[0][2] and pred[0][1] <= cy <= pred[0][3]
                    if same and not tracker.at_edge(pred[0], w, h, EDGE):
                        box = pred[0]
                        trk = tracker.start(f["rgb"], box)
                    if log:
                        log(
                            {
                                "t": round(t, 2),
                                "event": "refresh",
                                "pred": pred,
                                "conf": answer.get("conf"),
                                "kept": same,
                            }
                        )
                last_seen = _ground_point(box, w, h, altitude, attitude, state.position)
                wanted = follow.command(box, w, h, altitude, attitude)
                velocity = follow.ramp(velocity, wanted, 1.0 / CONTROL_HZ)
                client.moveByVelocityBodyFrameAsync(*velocity, 2.0 / CONTROL_HZ)
                history.append(follow.settled(box, w, h, altitude, attitude))
                if follow.finished(history):
                    rec["finished"] = True
                    client.hoverAsync().join()
                    break
        if trace:
            trace(t, f, box)
        while sim.pose(client)["t"] - start < t + 1.0 / CONTROL_HZ:
            time.sleep(0.005)
    rec["seconds"] = round(sim.pose(client)["t"] - start, 2)
    return rec
