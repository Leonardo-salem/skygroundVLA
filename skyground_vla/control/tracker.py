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


def step(tracker, frame) -> list[float] | None:
    """The target's box in the next frame, or None when CSRT reports it lost."""
    ok, (x, y, w, h) = tracker.update(np.asarray(frame)[:, :, ::-1].copy())
    return [float(x), float(y), float(x + w), float(y + h)] if ok and w > 0 and h > 0 else None
