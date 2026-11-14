"""Follow a target seen by the downward camera (D5, #111): centre it under the drone, descend while it stays centred,
and declare finished low above it.

The camera is fixed to the body, looking down, with image up = the drone's forward and image right = its right, 90
degrees across. A pixel maps to a point on the ground through the drone's attitude and its height: a drone that tilts
to accelerate sees the ground shifted (25 degrees of pitch move the picture by about 150 px), and aiming at the shifted
point accelerates it further, so the tilt is undone before aiming. Commands are velocities in the drone's heading
frame (forward, right, down) in m/s, as AirSim's moveByVelocityBodyFrame takes them, and change by at most ACCEL per
second, which keeps the tilt, and the jumps of the picture the tracker sees, small.

Finished uses the drone's own height rather than the box's size (the plan's first idea): a car's box grows with the
car's heading as well as with closeness, while the height is measured directly. Ending FINISH_HEIGHT above the
ground over a car's centre keeps the drone within the suite's 5 m of it (#109).
"""

import math

GAIN = 0.5  # 1/s: a 10 m offset asks for 5 m/s
ACCEL = 1.5  # m/s^2: about 9 degrees of tilt
MAX_SPEED = 5.0  # m/s, horizontal
MAX_DESCENT = 3.0  # m/s
CENTRED = 0.1  # share of the half image: within it the target counts as centred, for finishing
DESCEND = 0.2  # share of the half image: within it the drone descends
FINISH_HEIGHT = 3.5  # metres above the ground
FLOOR = 2.5  # never lower than this above the ground
HOLD_FRAMES = 10  # centred and low for this many frames in a row to declare finished
LEVEL = (1.0, 0.0, 0.0, 0.0)  # attitude (w, x, y, z) of a level drone facing north


def offset(box: list[float], width: int, height: int) -> tuple[float, float]:
    """The box centre's offset from the image centre as shares of the half image: (right, down), each in [-1, 1]."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return (cx - width / 2) / (width / 2), (cy - height / 2) / (height / 2)


def _rotate(q: tuple, v: tuple) -> tuple:
    """v rotated by the unit quaternion q = (w, x, y, z)."""
    w, u = q[0], q[1:]

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    c = cross(u, v)
    cc = cross(u, c)
    return tuple(v[i] + 2 * w * c[i] + 2 * cc[i] for i in range(3))


def ground_offset(
    box: list[float], width: int, height: int, altitude: float, attitude: tuple = LEVEL
) -> tuple[float, float]:
    """Metres from the point below the drone to the box centre on the ground, (forward, right) in the drone's
    heading frame; attitude is the drone's orientation (w, x, y, z), body to the NED world."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    focal = width / 2 / math.tan(math.radians(45))  # 90 degrees across
    north, east, down = _rotate(attitude, (-(cy - height / 2) / focal, (cx - width / 2) / focal, 1.0))
    down = max(down, 0.2)  # a ray at the horizon: aim far, not at infinity
    north, east = altitude * north / down, altitude * east / down
    w, x, y, z = attitude
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return north * math.cos(yaw) + east * math.sin(yaw), -north * math.sin(yaw) + east * math.cos(yaw)


def _centred(fwd: float, right: float, width: int, height: int, altitude: float, share: float = CENTRED) -> bool:
    """Whether a ground offset lies within `share` of the half footprint of a level camera."""
    return abs(right) <= share * altitude and abs(fwd) <= share * altitude * height / width


def command(
    box: list[float], width: int, height: int, altitude: float, attitude: tuple = LEVEL
) -> tuple[float, float, float]:
    """Velocity (forward, right, down) that moves the drone over the box centre and, once centred, down towards
    FINISH_HEIGHT."""
    fwd, right = ground_offset(box, width, height, altitude, attitude)
    vf, vr = GAIN * fwd, GAIN * right
    scale = min(1.0, MAX_SPEED / max(math.hypot(vf, vr), 1e-9))
    descend = 0.0
    if _centred(fwd, right, width, height, altitude, DESCEND) and altitude > FINISH_HEIGHT:
        descend = min(MAX_DESCENT, GAIN * (altitude - FINISH_HEIGHT), max(0.0, altitude - FLOOR))
    return vf * scale, vr * scale, descend


def ramp(previous: tuple, wanted: tuple, dt: float) -> tuple:
    """The command one step of dt seconds after `previous` on the way to `wanted`, changing by at most ACCEL * dt."""
    change = [w - p for w, p in zip(wanted, previous, strict=True)]
    size = math.sqrt(sum(c * c for c in change))
    k = min(1.0, ACCEL * dt / size) if size > 0 else 0.0
    return tuple(p + k * c for p, c in zip(previous, change, strict=True))


def settled(box: list[float], width: int, height: int, altitude: float, attitude: tuple = LEVEL) -> bool:
    """Whether this frame counts towards finishing: the target centred and the drone at FINISH_HEIGHT or below."""
    fwd, right = ground_offset(box, width, height, altitude, attitude)
    return _centred(fwd, right, width, height, altitude) and altitude <= FINISH_HEIGHT + 0.5


def finished(history: list[bool]) -> bool:
    """Finished once the last HOLD_FRAMES frames were all settled."""
    return len(history) >= HOLD_FRAMES and all(history[-HOLD_FRAMES:])
