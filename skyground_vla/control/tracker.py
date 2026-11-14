"""An online single-object tracker for live frames (D5, #111): OpenCV's CSRT, which D3 measured (#76: 96.41% of
train-scene targets held for 5 s, 16 ms per frame on the CPU) and which needs no future frames."""

import cv2
import numpy as np


def start(frame, box: list[float]):
    """A CSRT tracker on the box (x1, y1, x2, y2 in pixels) of an RGB frame (PIL image or array)."""
    tracker = cv2.TrackerCSRT_create()
    x1, y1, x2, y2 = box
    tracker.init(np.asarray(frame)[:, :, ::-1].copy(), (round(x1), round(y1), round(x2 - x1), round(y2 - y1)))
    return tracker


BAND = 0.15  # share of the frame along each edge


def at_edge(box: list[float], width: int, height: int, margin: float = 0.0) -> bool:
    """Whether the box reaches within `margin` pixels of the frame's edge with its centre in the BAND along that
    edge: a target only partly in view. A target filling the frame from close by reaches the edges with its centre
    in the middle, and is not at the edge."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return (
        (box[0] < margin and cx < BAND * width)
        or (box[1] < margin and cy < BAND * height)
        or (box[2] > width - margin and cx > (1 - BAND) * width)
        or (box[3] > height - margin and cy > (1 - BAND) * height)
    )


def step(tracker, frame) -> list[float] | None:
    """The target's box in the next frame, or None when CSRT reports it lost or the box runs off at the frame's
    edge (CSRT then clings to the edge and the box no longer follows the target)."""
    array = np.asarray(frame)
    ok, (x, y, w, h) = tracker.update(array[:, :, ::-1].copy())
    box = [float(x), float(y), float(x + w), float(y + h)]
    return box if ok and w > 0 and h > 0 and not at_edge(box, array.shape[1], array.shape[0]) else None
