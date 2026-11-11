"""Single-object trackers: given a clip's frames and the target's box in the first one, the target's box in every
frame, or None where the tracker reports it lost. D3 seeds them with the grounding model's answer (#76, #77).
"""

import functools

import numpy as np
import torch
from PIL import Image

from skyground_vla import REVISIONS

SAM2 = {"sam2.1-tiny": "facebook/sam2.1-hiera-tiny", "sam2.1-small": "facebook/sam2.1-hiera-small"}
METHODS = ("csrt", *SAM2)


def follow(method: str, frames: list[Image.Image], box: list[float]) -> list[list[float] | None]:
    """The target's box [x1, y1, x2, y2] in every frame (the first is the seed)."""
    if method == "csrt":
        return _csrt(frames, box)
    if method in SAM2:
        return _sam2(SAM2[method], frames, box)
    raise ValueError(f"unknown tracker: {method}")


def _csrt(frames, box):
    import cv2

    tracker = cv2.TrackerCSRT_create()
    x1, y1, x2, y2 = box
    # CSRT needs a box of a few pixels at least; tiny aerial vehicles are close to that
    w, h = max(x2 - x1, 4), max(y2 - y1, 4)
    tracker.init(np.asarray(frames[0])[:, :, ::-1].copy(), (round(x1), round(y1), round(w), round(h)))
    out = [list(box)]
    for frame in frames[1:]:
        ok, (x, y, w, h) = tracker.update(np.asarray(frame)[:, :, ::-1].copy())
        out.append([x, y, x + w, y + h] if ok else None)
    return out


@functools.cache
def _sam2_model(name):
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    model = Sam2VideoModel.from_pretrained(name, revision=REVISIONS[name], dtype=torch.bfloat16).to("cuda").eval()
    return model, Sam2VideoProcessor.from_pretrained(name, revision=REVISIONS[name])


@torch.no_grad()
def _sam2(name, frames, box):
    model, processor = _sam2_model(name)
    session = processor.init_video_session(video=frames, inference_device="cuda", dtype=torch.bfloat16)
    processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1, input_boxes=[[list(box)]])
    model(inference_session=session, frame_idx=0)
    size = [[session.video_height, session.video_width]]
    out = [None] * len(frames)
    for o in model.propagate_in_video_iterator(session):
        mask = processor.post_process_masks([o.pred_masks], original_sizes=size, binarize=True)[0][0, 0]
        ys, xs = torch.nonzero(mask, as_tuple=True)
        if len(xs):
            out[o.frame_idx] = [xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1]
    out[0] = list(box)
    return out
