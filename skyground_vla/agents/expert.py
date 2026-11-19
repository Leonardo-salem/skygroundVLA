"""D6's privileged expert (#124): a scripted pilot that knows where the target is and flies D6's words, for the
demonstrations the VLA learns from and, later, to label the states the VLA visits (DAgger).

It only acts on what the picture could show. While the target is visible in the frame (at least SEEN_SHARE of a
whole car's pixels), or was within the last MEMORY_S seconds, it flies over the target's true position; otherwise it
flies D5's search spiral around the start at the search height (a waypoint within WAYPOINT_M counts as reached:
full-speed words cannot stop on a point), and after losing a target it searches around the point where it last saw
it, as the D5 agent does. It never flies straight to a target out of view: a student that
sees only the frame could not learn that.

Each word holds a speed for one step and the drone carries its speed into the next, so the expert decides from the
point where the drone would come to rest if it braked now (the command ramps down at the words' ACCEL and the drone
follows the command about LAG_S late: assuming instant braking, the first smoke flights overshot by 6 m and swung
from side to side until the time ran out, and ignoring the command, still ahead of the drone's speed, by 3 m): it keeps moving along the axis with the larger remaining
offset while that point is more than half a step away from the goal, descends once it is within, and declares
finished at FINISH_HEIGHT or lower over the target. A target that is still driving is followed at the height the
drone has, never descended on (lower, the words are slower than the car): the expert names the word whose velocity is
closest to the car's velocity plus GAIN times the offset, "stop" included. Its velocity label is a proportional
command on the actual offset (D5's follow controller with the true position, plus the car's velocity while it
drives), on the label grid.
"""

import math

from skyground_vla.control import actions, search

LAG_S = 0.7  # seconds by which AirSim's velocity follows the command (smoke flights, #124)
MOVING = 0.5  # m/s: a target faster than this is driving
MEMORY_S = 5.0  # seconds a target out of sight is still flown to: it was just there (a car under a tree)
WAYPOINT_M = 8.0  # metres from a search waypoint that count as there (the view is about 64 x 80 m at 40 m)
SEEN_SHARE = 0.3  # share of a whole car's pixels at which the target counts as seen
FINISH_HEIGHT = 4.5  # metres above the ground
FINISH_TOL = 1.5  # metres from the target's centre, horizontally, to declare finished
CLIMB_MARGIN = 2.0  # metres below the search height at which a search climbs first
GAIN = 0.5  # 1/s, velocity labels: a 10 m offset asks for 5 m/s
REACH, REACH_M = 1.6, 5.0  # in_reach
SEARCH_STEP = 60.0  # D5's spiral (agents/modular.py)
SEARCH_LEGS = 16


def heading_frame(north: float, east: float, yaw_deg: float) -> tuple[float, float]:
    """A world (north, east) vector in the drone's heading frame: (forward, right)."""
    y = math.radians(yaw_deg)
    return north * math.cos(y) + east * math.sin(y), -north * math.sin(y) + east * math.cos(y)


def stop_point(drone: dict, accel: float = actions.ACCEL, lag: float = LAG_S) -> tuple[float, float]:
    """Where the drone comes to rest, (north, east), if it brakes now: the command (cn, ce, world frame; the drone's
    velocity if absent) ramps down at accel, and a velocity that follows its command with a first-order lag covers
    the command's distance plus lag times its own speed."""
    cn, ce = drone.get("cn", drone["vn"]), drone.get("ce", drone["ve"])
    k = math.hypot(cn, ce) / (2 * accel)
    return drone["n"] + cn * k + drone["vn"] * lag, drone["e"] + ce * k + drone["ve"] * lag


def tolerance(height: float) -> float:
    """Half the distance one step covers at this height, at least a metre."""
    return max(1.0, actions.speeds(height)[0] * actions.STEP_S / 2)


def seen(pixels: int, height: float, whole: float, frame_pixels: int) -> bool:
    """Whether the target counts as visible: at least SEEN_SHARE of a whole car's pixels at this height (whole is a
    car's pixel count from 30 m), or of a twentieth of the frame when the car is that close."""
    expected = whole * (30.0 / max(height, 1.0)) ** 2
    return pixels > 0 and pixels >= SEEN_SHARE * min(expected, frame_pixels / 20)


def in_reach(drone: dict, target: tuple) -> bool:
    """Whether the target could be in the frame: within REACH times the height, plus REACH_M, horizontally (the view
    reaches 1.28 times the height to its corners, and a 15 degree tilt moves it by 0.27). Outside, the target's
    pixels are not looked up (a quarter of a second each)."""
    return math.dist((drone["n"], drone["e"]), target[:2]) <= REACH * drone["height"] + REACH_M


def _axis_word(forward: float, right: float) -> str:
    if abs(forward) >= abs(right):
        return "forward" if forward > 0 else "back"
    return "right" if right > 0 else "left"


def _follow_word(drone: dict, goal: tuple[float, float], target_v: tuple[float, float]) -> str:
    """The horizontal word (or "stop") whose velocity is closest to the driving target's velocity plus GAIN times
    the offset to it."""
    y = drone["yaw"]
    forward, right = heading_frame(goal[0] - drone["n"], goal[1] - drone["e"], y)
    tf, tr = heading_frame(target_v[0], target_v[1], y)
    want = (tf + GAIN * forward, tr + GAIN * right)
    s = actions.speeds(drone["height"])[0]
    options = {"forward": (s, 0.0), "back": (-s, 0.0), "right": (0.0, s), "left": (0.0, -s), "stop": (0.0, 0.0)}
    return min(options, key=lambda w: math.dist(options[w], want))


def word(
    drone: dict,
    goal: tuple[float, float],
    chasing: bool,
    search_height: float,
    target_v: tuple[float, float] = (0.0, 0.0),
) -> str | None:
    """The expert's word. drone: {"n", "e", "height", "yaw", "vn", "ve"} (NED metres and m/s, height above the
    ground, yaw in degrees); goal: the target's (north, east) when chasing, else the search waypoint; target_v: the
    target's (north, east) velocity. None when a search waypoint is reached: the caller moves on to the next one."""
    h = drone["height"]
    if not chasing and h < search_height - CLIMB_MARGIN:
        return "up"
    if chasing and math.hypot(*target_v) > MOVING:
        return _follow_word(drone, goal, target_v)
    if not chasing and math.dist((drone["n"], drone["e"]), goal) <= WAYPOINT_M:
        return None
    sn, se = stop_point(drone)
    forward, right = heading_frame(goal[0] - sn, goal[1] - se, drone["yaw"])
    off = max(abs(forward), abs(right))
    if not chasing:
        return _axis_word(forward, right)
    if h <= FINISH_HEIGHT and off <= FINISH_TOL:
        return "finished"
    if off > tolerance(h):
        return _axis_word(forward, right)
    return "down"


def velocity(
    drone: dict,
    goal: tuple[float, float],
    chasing: bool,
    search_height: float,
    target_v: tuple[float, float] = (0.0, 0.0),
) -> tuple:
    """The expert's velocity label (forward, right, down, yaw rate) on the label grid: towards the goal at GAIN per
    metre plus a driving target's velocity (a search at full speed), capped at the words' speed for this height;
    down at the words' climb speed once within tolerance of a chased target that stands still; up first when a
    search is too low."""
    h = drone["height"]
    hs, vs = actions.speeds(h)
    if not chasing and h < search_height - CLIMB_MARGIN:
        return actions.quantize((0.0, 0.0, -vs, 0.0))
    forward, right = heading_frame(goal[0] - drone["n"], goal[1] - drone["e"], drone["yaw"])
    driving = chasing and math.hypot(*target_v) > MOVING
    if chasing:
        tf, tr = heading_frame(target_v[0], target_v[1], drone["yaw"])
        vf, vr = tf + GAIN * forward, tr + GAIN * right
    else:
        size = max(math.hypot(forward, right), 1e-9)
        vf, vr = hs * forward / size, hs * right / size
    k = min(1.0, hs / max(math.hypot(vf, vr), 1e-9))
    vf, vr = vf * k, vr * k
    down = 0.0
    if chasing and not driving and max(abs(forward), abs(right)) <= tolerance(h) and h > FINISH_HEIGHT:
        down = min(vs, max(0.0, (h - actions.FLOOR) / actions.STEP_S))
    return actions.quantize((vf, vr, down, 0.0))


def state(client, ground_z: float) -> dict:
    """The drone's state for word(): NED position and velocity, height above the ground at ground_z, yaw, attitude."""
    from skyground_vla.sim import airsim as sim

    k = client.getMultirotorState().kinematics_estimated
    p, v, q = k.position, k.linear_velocity, k.orientation
    return {
        "n": p.x_val,
        "e": p.y_val,
        "z": p.z_val,
        "height": ground_z - p.z_val,
        "yaw": sim.yaw(q.w_val, q.x_val, q.y_val, q.z_val),
        "vn": v.x_val,
        "ve": v.y_val,
        "vd": v.z_val,
        "q": [q.w_val, q.x_val, q.y_val, q.z_val],
    }


def fly(
    client, episode: dict, frames, target_pixels, whole: float, time_limit: float, record=None, policy=None
) -> dict:
    """Fly one episode already set up in the simulator. frames() -> {"rgb", "tir", ...} the downward camera now;
    target_pixels() -> (box or None, pixel count) of the target in the camera now; whole: a car's pixel count from
    30 m; record(step) gets every step's state, frames and labels before the step is flown. With policy(frames,
    drone) -> word, the policy flies and the expert only labels the states it visits (DAgger): each step records
    the expert's word and the policy's ("did"), and the flight ends when the policy declares finished. Returns the
    episode's record: whether it declared finished, its steps and seconds."""
    from skyground_vla.scenarios import airsim_nh as nh
    from skyground_vla.sim import airsim as sim

    ground_z, search_height = episode["target"]["z"], episode["height"]
    t0 = sim.pose(client)["t"]
    waypoints, wp = search.spiral(tuple(episode["start"]), SEARCH_STEP, SEARCH_LEGS), 0
    last_seen, command = None, (0.0, 0.0, 0.0)
    rec = {"finished": False, "steps": 0, "seen_steps": 0, "words": {}}

    def on_tick(now):
        nh.move_target(client, episode, now - t0)

    while (t := sim.pose(client)["t"] - t0) < time_limit:
        nh.move_target(client, episode, t)
        client.simPause(True)  # frames, state and the target's pixels from the same moment
        f = frames()
        drone = state(client, ground_z)
        target = nh.target_position(episode, t)
        before, after = nh.target_position(episode, max(0.0, t - 0.1)), nh.target_position(episode, t + 0.1)
        dt = t + 0.1 - max(0.0, t - 0.1)
        target_v = ((after[0] - before[0]) / dt, (after[1] - before[1]) / dt)
        y = math.radians(drone["yaw"])
        drone["cn"] = command[0] * math.cos(y) - command[1] * math.sin(y)
        drone["ce"] = command[0] * math.sin(y) + command[1] * math.cos(y)
        box, pixels = None, 0
        if in_reach(drone, target):
            box, pixels = target_pixels()
        asked = policy(f, drone) if policy else None  # the policy answers about the same moment
        client.simPause(False)
        w, h = f["rgb"].size
        visible = seen(pixels, drone["height"], whole, w * h)
        if visible:
            last_seen = (t, target[:2])
        chasing = last_seen is not None and t - last_seen[0] <= MEMORY_S
        if chasing:
            goal = target[:2]
        else:
            if last_seen is not None:  # lost: search around the point where it was last seen
                waypoints = [last_seen[1]] + search.spiral(last_seen[1], SEARCH_STEP, SEARCH_LEGS)
                wp, last_seen = 0, None
            while wp < len(waypoints) and word(drone, waypoints[wp], False, search_height) is None:
                wp += 1
            if wp == len(waypoints):
                break
            goal = waypoints[wp]
        moving = target_v if chasing else (0.0, 0.0)
        say = word(drone, goal, chasing, search_height, moving)
        label = velocity(drone, goal, chasing, search_height, moving)
        did = asked or say
        rec["steps"] += 1
        rec["seen_steps"] += visible
        rec["words"][did] = rec["words"].get(did, 0) + 1
        if policy:
            rec["agree"] = rec.get("agree", 0) + (did == say)
        if record:
            record(
                {
                    "t": round(t, 3),
                    "drone": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in drone.items()},
                    "command": [round(c, 3) for c in command],
                    "target": [round(c, 3) for c in target],
                    "target_v": [round(c, 3) for c in target_v],
                    "box": box,
                    "pixels": pixels,
                    "visible": visible,
                    "chasing": chasing,
                    "word": say,
                    "velocity": list(label),
                    "frames": f,
                }
                | ({"did": did} if policy else {})
            )
        if did == "finished":
            rec["finished"] = True
            client.hoverAsync().join()
            break
        command = actions.execute(client, actions.setpoint(did, drone["height"]), command, on_tick)
    rec["seconds"] = round(sim.pose(client)["t"] - t0, 2)
    return rec
