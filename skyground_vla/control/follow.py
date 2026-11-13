"""Follow a target seen by the downward camera (D5, #111): centre it under the drone, descend while it stays centred,
and declare finished low above it.

The camera looks straight down with image up = the drone's forward and image right = its right, 90 degrees across, so
a pixel offset maps to metres on the ground through the height above it. Commands are body-frame velocities (forward,
right, down) in m/s, as AirSim's moveByVelocityBodyFrame takes them.

Finished uses the drone's own height rather than the box's size (the plan's first idea): a car's box grows with the
car's heading as well as with closeness, while the height is measured directly. Ending FINISH_HEIGHT above the
ground over a car's centre keeps the drone within the suite's 5 m of it (#109).
"""

import math

GAIN = 0.5  # 1/s: a 10 m offset asks for 5 m/s
MAX_SPEED = 5.0  # m/s, horizontal
MAX_DESCENT = 2.0  # m/s
CENTRED = 0.1  # share of the half image: within it the target counts as centred
FINISH_HEIGHT = 4.5  # metres above the ground
FLOOR = 3.0  # never lower than this above the ground
HOLD_FRAMES = 10  # centred and low for this many frames in a row to declare finished


def offset(box: list[float], width: int, height: int) -> tuple[float, float]:
    """The box centre's offset from the image centre as shares of the half image: (right, down), each in [-1, 1]."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return (cx - width / 2) / (width / 2), (cy - height / 2) / (height / 2)


def ground_offset(box: list[float], width: int, height: int, altitude: float) -> tuple[float, float]:
    """Metres from the point below the drone to the box centre on the ground: (forward, right)."""
    right, down = offset(box, width, height)
    half_width = altitude * math.tan(math.radians(45))  # 90 degrees across
    return -down * half_width * height / width, right * half_width


def command(box: list[float], width: int, height: int, altitude: float) -> tuple[float, float, float]:
    """Velocity (forward, right, down) that moves the drone over the box centre and, once centred, down towards
    FINISH_HEIGHT."""
    fwd, right = ground_offset(box, width, height, altitude)
    vf, vr = GAIN * fwd, GAIN * right
    scale = min(1.0, MAX_SPEED / max(math.hypot(vf, vr), 1e-9))
    ox, oy = offset(box, width, height)
    descend = 0.0
    if abs(ox) <= CENTRED and abs(oy) <= CENTRED and altitude > FINISH_HEIGHT:
        descend = min(MAX_DESCENT, GAIN * (altitude - FINISH_HEIGHT), max(0.0, altitude - FLOOR))
    return vf * scale, vr * scale, descend


def settled(box: list[float], width: int, height: int, altitude: float) -> bool:
    """Whether this frame counts towards finishing: the target centred and the drone at FINISH_HEIGHT or below."""
    ox, oy = offset(box, width, height)
    return abs(ox) <= CENTRED and abs(oy) <= CENTRED and altitude <= FINISH_HEIGHT + 0.5


def finished(history: list[bool]) -> bool:
    """Finished once the last HOLD_FRAMES frames were all settled."""
    return len(history) >= HOLD_FRAMES and all(history[-HOLD_FRAMES:])
