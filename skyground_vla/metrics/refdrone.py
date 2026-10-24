"""RefDrone scoring, ported from the benchmark's mmdet/evaluation/metrics/refdrone_metric.py
(github.com/sunzc-sunny/refdrone @ 86314ec) and mmdet's bbox_overlaps.

The original keeps only boxes with score >= 0.7; a VLM answer has no scores, so every box counts. An answer that
could not be parsed (None) counts as wrong: it misses every target, and on a no-target expression it is an FP.
"""

import numpy as np
import torch

IOU = 0.5


def iou_matrix(a: list, b: list) -> np.ndarray:
    """IoU of every box in a with every box in b, in float32 with no +1 on sizes, as mmdet's bbox_overlaps."""
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    w = np.maximum(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0)
    h = np.maximum(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0)
    overlap = w * h
    return overlap / np.maximum(area_a[:, None] + area_b[None, :] - overlap, np.float32(1e-6))


def expression(pred: list | None, targets: list) -> dict:
    """Instance tp / fp / fn / tn of one expression, and whether the whole answer is right (image level)."""
    if not targets:
        wrong = pred is None or len(pred) > 0
        return {"tp": 0, "fp": int(wrong), "fn": 0, "tn": int(not wrong), "correct": not wrong}
    pred = pred or []
    # Greedy: take the highest remaining IoU pair while it is >= 0.5. Ties go wherever torch.topk puts them, as in
    # the original.
    iou = torch.from_numpy(iou_matrix(pred, targets))
    tp = 0
    for _ in range(min(len(pred), len(targets))):
        value, index = torch.topk(iou.flatten(0, 1), 1)
        if value < IOU:
            break
        tp += 1
        iou[index[0] // len(targets), :] = 0.0
        iou[:, index[0] % len(targets)] = 0.0
    fp, fn = len(pred) - tp, len(targets) - tp
    # image-level credit only for an instance F1 of 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": 0, "correct": fp == 0 and fn == 0}


def _pct(a: int, b: int) -> float:
    return round(100 * a / b, 2) if b else 0.0


def score(counts: list[dict]) -> dict:
    """The paper's four columns, in percent, from expression() results."""
    inst = {k: sum(c[k] for c in counts) for k in ("tp", "fp", "fn", "tn")}
    # Image level: a target expression is a TP when right, else an FN; a no-target expression a TN or an FP.
    img = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for c in counts:
        no_target = c["tp"] + c["fn"] == 0  # tp + fn is the number of targets
        img[("tn" if c["correct"] else "fp") if no_target else ("tp" if c["correct"] else "fn")] += 1
    return {
        "n": len(counts),
        "f1_inst": _pct(2 * inst["tp"], 2 * inst["tp"] + inst["fp"] + inst["fn"]),
        "acc_inst": _pct(inst["tp"] + inst["tn"], sum(inst.values())),
        "f1_img": _pct(2 * img["tp"], 2 * img["tp"] + img["fp"] + img["fn"]),
        "acc_img": _pct(img["tp"] + img["tn"], sum(img.values())),
        "instance": inst,
        "image": img,
    }


def score_by(rows: list[dict], key: str) -> dict:
    """The four columns per value of a sample field (e.g. illumination), from rows with expression() results."""
    groups = {}
    for r in rows:
        if key in r:
            groups.setdefault(r[key], []).append(r)
    cols = ("n", "f1_inst", "acc_inst", "f1_img", "acc_img")
    return {value: {c: s[c] for c in cols} for value, s in ((v, score(g)) for v, g in sorted(groups.items()))}
