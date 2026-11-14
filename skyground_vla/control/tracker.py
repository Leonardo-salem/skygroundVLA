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


def inside(box: list[float], width: int, height: int, margin: float = 0.0) -> bool:
    """Whether the box lies within the frame, at least `margin` pixels from its edges."""
    return box[0] >= margin and box[1] >= margin and box[2] <= width - margin and box[3] <= height - margin


def step(tracker, frame) -> list[float] | None:
    """The target's box in the next frame, or None when CSRT reports it lost or the box runs off the frame (CSRT
    then clings to the edge and the box no longer follows the target)."""
    array = np.asarray(frame)
    ok, (x, y, w, h) = tracker.update(array[:, :, ::-1].copy())
    box = [float(x), float(y), float(x + w), float(y + h)]
    return box if ok and w > 0 and h > 0 and inside(box, array.shape[1], array.shape[0]) else None
