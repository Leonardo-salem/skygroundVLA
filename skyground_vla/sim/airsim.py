"""AirSim client (D4a): connect to a world started by scripts/airsim.sh, fly, and read the drone's cameras and pose.

AirSim works in NED: x north, y east, z down, in metres. `pose` reports height above the start point as positive.
The camera used is the downward one, as in the D2 / D3 data. The airsim package is imported only where it is needed,
so the conversions here are testable without it.
"""

import math

import numpy as np
from PIL import Image

PORT = 41451
CAMERA = "bottom_center"
# AirSim ImageType values for the views used here
KINDS = {"rgb": 0, "seg": 5, "tir": 7}


def connect(host: str = "127.0.0.1", port: int = PORT, timeout: int = 60):
    """A multirotor client with API control on and the drone armed."""
    import airsim

    client = airsim.MultirotorClient(ip=host, port=port, timeout_value=timeout)
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    return client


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
