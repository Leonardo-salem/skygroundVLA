"""What the model is asked, and how its answers are written and parsed.

Boxes are on Qwen's 0-1000 grid of the image width and height (scoring them as pixels gave 0.0 in thermoground), so
the processor's resize does not enter the mapping.
"""

import re

MIN_PIXELS = 65536
MAX_PIXELS = 1_000_000

# Zero-shot: Qwen's native JSON box list. Fine-tuned: plain boxes, 16 tokens a box against 29 for the JSON list
# (45 with the labels the zero-shot model adds).
LOCATE = 'Locate every object described by: "{expr}".'
REPLY = {
    "json": 'Reply with only a JSON list with one {{"bbox_2d": [x1, y1, x2, y2]}} per matching object, or [] if nothing '
    "matches.",
    "plain": 'Reply with only the boxes as "x1 y1 x2 y2; x1 y1 x2 y2", or none.',
}
# thermoground's two-image input: RGB first, thermal second, boxes on the RGB image.
TWO_IMAGES = "Image 1 is an RGB image and image 2 is a thermal infrared image of the same scene."
ON_IMAGE_1 = "The boxes refer to image 1."
# thermoground v1.0-phase1's own prompts (thermoground/prompts.py), to score its adapters as they were trained: one box
# as JSON, which parse_boxes reads.
THERMOGROUND = {
    1: 'Locate the object described by: "{expr}". Reply with only the bounding box as JSON.',
    2: f'{TWO_IMAGES} Locate the object described by: "{{expr}}". The bounding box refers to image 1. Reply with only '
    "the bounding box as JSON.",
}
ANSWERS = (*REPLY, "thermoground")


def messages(expr: str, n_images: int = 1, answer: str = "json") -> list[dict]:
    if answer == "thermoground":
        text = THERMOGROUND[n_images].format(expr=expr)
    else:
        parts = [LOCATE, REPLY[answer]] if n_images == 1 else [TWO_IMAGES, LOCATE, ON_IMAGE_1, REPLY[answer]]
        text = " ".join(parts).format(expr=expr)
    return [{"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": text}]}]


def to_model(box: list, w: int, h: int) -> list[int]:
    return [round(box[0] * 1000 / w), round(box[1] * 1000 / h), round(box[2] * 1000 / w), round(box[3] * 1000 / h)]


def from_model(box: list, w: int, h: int) -> list[float]:
    x1, y1, x2, y2 = box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000
    return [min(max(x1, 0), w), min(max(y1, 0), h), min(max(x2, 0), w), min(max(y2, 0), h)]


_NUM = r"-?\d+(?:\.\d+)?"
_BOX = re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*\]")
_PLAIN_BOX = re.compile(rf"\s*({_NUM})\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*")
_EMPTY = re.compile(r"\s*(?:```(?:json)?\s*)?\[\s*\]\s*(?:```)?\s*")


def answer_text(targets: list, w: int, h: int) -> str:
    """The plain answer: boxes on the 0-1000 grid in reading order (top to bottom, then left to right), or none."""
    boxes = sorted((to_model(b, w, h) for b in targets), key=lambda b: (b[1], b[0]))
    return "; ".join(" ".join(map(str, b)) for b in boxes) if boxes else "none"


def parse_plain(text: str) -> list[list[float]] | None:
    """Boxes of a plain answer, [] for none, None if any part is malformed (counted as wrong)."""
    if text.strip() == "none":
        return []
    boxes = []
    for part in text.split(";"):
        m = _PLAIN_BOX.fullmatch(part)
        if not m:
            return None
        boxes.append([float(v) for v in m.groups()])
    return boxes


def parse(text: str, answer: str) -> list[list[float]] | None:
    return parse_plain(text) if answer == "plain" else parse_boxes(text)


def boxes_in_pixels(text: str, answer: str, w: int, h: int) -> list[list[float]] | None:
    """The answer's boxes in pixels of a w x h image (the original, however the model input was resized)."""
    boxes = parse(text, answer)
    return None if boxes is None else [from_model(b, w, h) for b in boxes]


def parse_boxes(text: str) -> list[list[float]] | None:
    """Every [x1, y1, x2, y2] in a JSON answer, [] for an empty list, None for anything else (counted as wrong).

    A list cut off by the token limit keeps its complete boxes.
    """
    boxes = [[float(v) for v in m.groups()] for m in _BOX.finditer(text)]
    if boxes:
        return boxes
    return [] if _EMPTY.fullmatch(text) else None
