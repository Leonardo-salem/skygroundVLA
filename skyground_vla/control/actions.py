"""D6's action space (#124): the nine words of the D5 baseline plus "stop", each a velocity set point held for one
decision step of STEP_S simulated seconds, and the velocity labels (forward, right, down speeds and yaw rate on a
fixed grid) that the velocity variant learns. "stop" brakes and holds the height: with words that are speeds, a drone
following a car that is still driving needs to slow down without descending (descending lowers its top speed).

A word is a speed rather than a distance: AirSim's moveToPosition does not stop at its goal (a 5 m step returned at
4 m/s and 9-14 degrees of tilt), and stopping after every step averages about 1.3 m/s, too slow to search or to
follow a driving car. Horizontal speed scales with the height above the ground, so one step moves the downward
picture by the same share at any height (8 m/s at 40 m: a tenth of the view across); vertical speed scales the same
way, capped. At 5 m/s and 3 m/s the expert's searches ended at 85-117 s of the suite's 120 (#125): too close for a
student. Commands ramp at ACCEL, as D5's follow controller does, which keeps the tilt and the jumps of the
picture small. Velocities are in the drone's heading frame (forward, right, down) in m/s, as AirSim's
moveByVelocityBodyFrame takes them; yaw rate in degrees per second, clockwise.
"""

import math
import time

WORDS = ("forward", "back", "left", "right", "up", "down", "yaw_left", "yaw_right", "stop", "finished")
STEP_S = 1.0  # simulated seconds per decision
CONTROL_HZ = 10.0  # set point updates within a step
ACCEL = 2.5  # m/s^2: about 14 degrees of tilt
SPEED_SHARE = 1 / 5  # horizontal m/s per metre of height
CLIMB_SHARE = 1 / 4  # vertical m/s per metre of height
MIN_SPEED, MAX_SPEED = 0.5, 8.0
MIN_CLIMB, MAX_CLIMB = 1.0, 4.0
TURN_RATE = 30.0  # degrees per second
FLOOR = 2.5  # metres above the ground: never lower
CEILING = 60.0  # metres above the ground: never higher
GRID = 0.5  # m/s, velocity labels
YAW_GRID = 10.0  # degrees per second, velocity labels


def speeds(height: float) -> tuple[float, float]:
    """(horizontal, vertical) speed of a word at this height above the ground, m/s."""
    horizontal = min(MAX_SPEED, max(MIN_SPEED, SPEED_SHARE * height))
    vertical = min(MAX_CLIMB, max(MIN_CLIMB, CLIMB_SHARE * height))
    return horizontal, vertical


def setpoint(word: str, height: float) -> tuple[float, float, float, float]:
    """The velocity (forward, right, down, yaw rate) a word asks for at this height; "stop", "finished" and unknown
    words hover. Down stops at FLOOR and up at CEILING within the step."""
    h, v = speeds(height)
    forward = {"forward": h, "back": -h}.get(word, 0.0)
    right = {"right": h, "left": -h}.get(word, 0.0)
    down = 0.0
    if word == "down":
        down = min(v, max(0.0, (height - FLOOR) / STEP_S))
    elif word == "up":
        down = -min(v, max(0.0, (CEILING - height) / STEP_S))
    yaw = {"yaw_right": TURN_RATE, "yaw_left": -TURN_RATE}.get(word, 0.0)
    return forward, right, down, yaw


def quantize(velocity: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """A velocity label on the fixed grid: GRID m/s for the speeds, YAW_GRID degrees per second for the yaw rate."""
    f, r, d, y = velocity
    return tuple(round(v / GRID) * GRID + 0.0 for v in (f, r, d)) + (round(y / YAW_GRID) * YAW_GRID + 0.0,)


def _toward(previous: tuple, wanted: tuple, step: float) -> tuple:
    change = [w - p for w, p in zip(wanted, previous, strict=True)]
    size = math.sqrt(sum(c * c for c in change))
    k = min(1.0, step / size) if size > 0 else 0.0
    return tuple(p + k * c for p, c in zip(previous, change, strict=True))


def ramp(previous: tuple, wanted: tuple, dt: float, accel: float = ACCEL) -> tuple:
    """The (forward, right, down) command dt seconds after `previous` on the way to `wanted`: the horizontal part
    and the vertical part each change by at most accel * dt (a descent does not slow the braking)."""
    horizontal = _toward(tuple(previous[:2]), tuple(wanted[:2]), accel * dt)
    vertical = _toward((previous[2],), (wanted[2],), accel * dt)
    return horizontal + vertical


def execute(client, wanted: tuple, velocity: tuple, on_tick=None) -> tuple:
    """Fly one decision step: STEP_S simulated seconds at CONTROL_HZ, ramping the (forward, right, down) command
    from `velocity` towards `wanted` and holding its yaw rate; on_tick(t) runs before every update (to move a
    driving target). Returns the last (forward, right, down) command, the next step's start."""
    import airsim

    from skyground_vla.sim import airsim as sim

    now = sim.pose(client)["t"]
    end = now + STEP_S
    v = tuple(velocity)
    while now < end - 1e-3:
        if on_tick:
            on_tick(now)
        v = ramp(v, tuple(wanted[:3]), 1.0 / CONTROL_HZ)
        client.moveByVelocityBodyFrameAsync(*v, 2.0 / CONTROL_HZ, yaw_mode=airsim.YawMode(True, wanted[3]))
        tick = min(now + 1.0 / CONTROL_HZ, end)
        while (now := sim.pose(client)["t"]) < tick:
            time.sleep(0.003)
    return v
