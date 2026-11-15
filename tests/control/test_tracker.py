import numpy as np

from skyground_vla.control import tracker


def frame_with_square(x, y, size=30):
    rng = np.random.default_rng(0)
    img = (rng.random((240, 320, 3)) * 60).astype(np.uint8)
    img[y : y + size, x : x + size] = (230, 200, 30)
    return img


def test_csrt_follows_a_moving_square():
    t = tracker.start(frame_with_square(100, 100), [100, 100, 130, 130])
    box = None
    for k in range(1, 11):
        box = tracker.step(t, frame_with_square(100 + 4 * k, 100 + 2 * k))
    assert box is not None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    assert abs(cx - (140 + 15)) < 6 and abs(cy - (120 + 15)) < 6


def test_at_edge_is_a_small_box_cut_by_the_frame():
    assert not tracker.at_edge([10, 10, 50, 50], 640, 512)
    assert tracker.at_edge([-1, 10, 30, 50], 640, 512)
    assert tracker.at_edge([600, 10, 640, 50], 640, 512, margin=4)
    # a car filling the frame from close by touches the edges with its centre in the middle
    assert not tracker.at_edge([180, -5, 450, 520], 640, 512, margin=4)
