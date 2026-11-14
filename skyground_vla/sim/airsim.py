"""AirSim client (D4a): connect to a world started by scripts/airsim.sh, fly, and read the drone's cameras and pose.

AirSim works in NED: x north, y east, z down, in metres. `pose` reports height above the start point as positive.
The camera used is the downward one, as in the D2 / D3 data. The airsim package is imported only where it is needed,
so the conversions here are testable without it.

Synthetic thermal (#99): AirSim's infrared view draws each object's segmentation ID as its grey level, so `set_heat`
assigns IDs by object name: vehicles hottest, animals warm, roofs and roads above walls, vegetation and water cool.
It is not a physical thermal simulation (no emissivity, sun, time of day or engine state; every car is hot), so it
likely overstates what thermal adds, and every result that uses it says "synthetic thermal".
"""

import math

import numpy as np
from PIL import Image

PORT = 41451
CAMERA = "bottom_center"
# AirSim ImageType values for the views used here
KINDS = {"rgb": 0, "seg": 5, "tir": 7}
# (object name regex, ID drawn as heat) for AirSimNH, applied in order: later patterns override earlier ones
HEAT = [
    (r".*", 60),
    (r"(Road|Street|Driveway|driveway).*", 95),
    (r"(Wall|House|Cladding|Chimney|Garage|Porch|Veranda).*", 80),
    (r"Roof.*", 110),
    (r"(Hedge|Garden|Tree|Fir|Birch|Oak|Leaves|InstancedFoliageActor|Landscape|Fence).*", 45),
    (r"(Swimming|Pool).*", 25),
    (r"(Deer|Raccoon).*", 200),
    (r"Car.*", 215),
]


def connect(host: str = "127.0.0.1", port: int = PORT, timeout: int = 60, fly: bool = True):
    """A multirotor client with API control on and the drone armed; with `fly` False, a client for a world started
    without a drone (`scripts/airsim.sh <world> cv`), whose camera is placed with simSetVehiclePose."""
    import airsim

    client = airsim.MultirotorClient(ip=host, port=port, timeout_value=timeout)
    client.confirmConnection()
    if fly:
        client.enableApiControl(True)
        client.armDisarm(True)
    return client


def set_heat(client, table: list[tuple[str, int]] = HEAT) -> None:
    """Assign each object its synthetic heat (segmentation ID) by name, in table order."""
    for pattern, heat in table:
        if not client.simSetSegmentationObjectID(pattern, heat, True):
            raise ValueError(f"no object matches {pattern!r}")


def take_off(client, height: float, speed: float = 5.0) -> None:
    """Take off and climb to `height` metres above the start point."""
    client.takeoffAsync().join()
    client.moveToZAsync(-height, speed).join()


def to_image(response) -> Image.Image:
    """An uncompressed AirSim image response (BGR bytes) as an RGB image."""
    pixels = np.frombuffer(response.image_data_uint8, np.uint8).reshape(response.height, response.width, 3)
    return Image.fromarray(pixels[:, :, ::-1].copy())


def frames(client, kinds: tuple[str, ...] = ("rgb", "tir"), camera: str = CAMERA) -> dict[str, Image.Image]:
    """One image per view ("rgb", "tir", "seg"), all rendered at the same simulation step."""
    import airsim

    requests = [airsim.ImageRequest(camera, KINDS[k], False, False) for k in kinds]
    return {k: to_image(r) for k, r in zip(kinds, client.simGetImages(requests), strict=True)}


def yaw(w: float, x: float, y: float, z: float) -> float:
    """Heading in degrees from a quaternion, clockwise from north (NED)."""
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def pose(client) -> dict:
    """Position in metres (x north, y east, height up), heading in degrees, simulation time in seconds."""
    state = client.getMultirotorState()
    p, q = state.kinematics_estimated.position, state.kinematics_estimated.orientation
    return {
        "x": p.x_val,
        "y": p.y_val,
        "height": -p.z_val,
        "yaw": yaw(q.w_val, q.x_val, q.y_val, q.z_val),
        "t": state.timestamp / 1e9,
    }
