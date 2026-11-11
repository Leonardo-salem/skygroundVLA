import socket
from types import SimpleNamespace

import numpy as np
import pytest

from skyground_vla.sim import airsim as sim


def test_to_image_turns_bgr_into_rgb():
    bgr = np.zeros((2, 3, 3), np.uint8)
    bgr[0, 0] = (255, 0, 0)  # blue in AirSim's BGR bytes
    image = sim.to_image(SimpleNamespace(image_data_uint8=bgr.tobytes(), width=3, height=2))
    assert image.size == (3, 2)
    assert image.getpixel((0, 0)) == (0, 0, 255)


def test_yaw():
    assert sim.yaw(1, 0, 0, 0) == 0
    s = np.sqrt(0.5)
    assert sim.yaw(s, 0, 0, s) == pytest.approx(90)
    assert sim.yaw(s, 0, 0, -s) == pytest.approx(-90)


def _running(port=sim.PORT):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


@pytest.mark.gpu
@pytest.mark.skipif(not _running(), reason="no AirSim world running (scripts/airsim.sh AirSimNH)")
def test_take_off_and_frames():
    client = sim.connect()
    client.reset()
    client.enableApiControl(True)
    client.armDisarm(True)
    sim.take_off(client, 10)
    assert sim.pose(client)["height"] == pytest.approx(10, abs=1.5)
    images = sim.frames(client, ("rgb", "tir", "seg"))
    assert {im.size for im in images.values()} == {(640, 512)}
    client.reset()
