import random

import numpy as np
import pytest
import torch

from skyground_vla.metrics import refdrone

A = [100, 100, 200, 200]
B = [300, 300, 340, 360]
FAR = [800, 800, 900, 900]


def test_perfect():
    assert refdrone.expression([A, B], [A, B]) == {"tp": 2, "fp": 0, "fn": 0, "tn": 0, "correct": True}


def test_extra_box():
    assert refdrone.expression([A, FAR], [A]) == {"tp": 1, "fp": 1, "fn": 0, "tn": 0, "correct": False}


def test_missing_box():
    assert refdrone.expression([A], [A, B]) == {"tp": 1, "fp": 0, "fn": 1, "tn": 0, "correct": False}


def test_no_target_without_boxes():
    assert refdrone.expression([], []) == {"tp": 0, "fp": 0, "fn": 0, "tn": 1, "correct": True}


def test_no_target_with_boxes_is_one_fp():
    assert refdrone.expression([A, B, FAR], []) == {"tp": 0, "fp": 1, "fn": 0, "tn": 0, "correct": False}


def test_unparsed_is_wrong():
    assert refdrone.expression(None, [A, B]) == {"tp": 0, "fp": 0, "fn": 2, "tn": 0, "correct": False}
    assert refdrone.expression(None, []) == {"tp": 0, "fp": 1, "fn": 0, "tn": 0, "correct": False}


def test_iou_threshold_is_inclusive():
    half = [100, 100, 200, 150]  # IoU 0.5 with A
    assert refdrone.expression([half], [A])["tp"] == 1
    assert refdrone.expression([[100, 100, 200, 149]], [A])["tp"] == 0


def test_one_box_matches_one_target():
    assert refdrone.expression([A, A], [A]) == {"tp": 1, "fp": 1, "fn": 0, "tn": 0, "correct": False}
    assert refdrone.expression([A], [A, A]) == {"tp": 1, "fp": 0, "fn": 1, "tn": 0, "correct": False}


def test_score():
    counts = [
        refdrone.expression([A], [A]),  # image TP
        refdrone.expression([A, FAR], [A]),  # image FN
        refdrone.expression([], []),  # image TN
        refdrone.expression([B], []),  # image FP
    ]
    s = refdrone.score(counts)
    assert s["instance"] == {"tp": 2, "fp": 2, "fn": 0, "tn": 1}
    assert s["image"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert s["f1_inst"] == round(100 * 4 / 6, 2) and s["acc_inst"] == 60.0
    assert s["f1_img"] == round(100 * 2 / 4, 2) and s["acc_img"] == 50.0


def _bbox_overlaps(bboxes1, bboxes2, eps=1e-6):
    """mmdet's bbox_overlaps (mode iou, use_legacy_coordinate False), verbatim apart from the removed options."""
    bboxes1 = bboxes1.astype(np.float32)
    bboxes2 = bboxes2.astype(np.float32)
    rows = bboxes1.shape[0]
    cols = bboxes2.shape[0]
    ious = np.zeros((rows, cols), dtype=np.float32)
    if rows * cols == 0:
        return ious
    exchange = False
    if bboxes1.shape[0] > bboxes2.shape[0]:
        bboxes1, bboxes2 = bboxes2, bboxes1
        ious = np.zeros((cols, rows), dtype=np.float32)
        exchange = True
    area1 = (bboxes1[:, 2] - bboxes1[:, 0]) * (bboxes1[:, 3] - bboxes1[:, 1])
    area2 = (bboxes2[:, 2] - bboxes2[:, 0]) * (bboxes2[:, 3] - bboxes2[:, 1])
    for i in range(bboxes1.shape[0]):
        x_start = np.maximum(bboxes1[i, 0], bboxes2[:, 0])
        y_start = np.maximum(bboxes1[i, 1], bboxes2[:, 1])
        x_end = np.minimum(bboxes1[i, 2], bboxes2[:, 2])
        y_end = np.minimum(bboxes1[i, 3], bboxes2[:, 3])
        overlap = np.maximum(x_end - x_start, 0) * np.maximum(y_end - y_start, 0)
        union = area1[i] + area2 - overlap
        union = np.maximum(union, eps)
        ious[i, :] = overlap / union
    if exchange:
        ious = ious.T
    return ious


def _original_tp(pred, targets, iou_thrs=0.5):
    """The matching loop of RefDroneMetric.compute_metrics for one target expression."""
    iou = torch.from_numpy(_bbox_overlaps(np.array(pred).reshape(-1, 4), np.array(targets).reshape(-1, 4)))
    num_prediction, num_gt, TP = len(pred), len(targets), 0
    for _ in range(min(num_prediction, num_gt)):
        top_value, top_index = torch.topk(iou.flatten(0, 1), 1)
        if top_value < iou_thrs:
            break
        top_index_x = top_index // num_gt
        top_index_y = top_index % num_gt
        TP += 1
        iou[top_index_x[0], :] = 0.0
        iou[:, top_index_y[0]] = 0.0
    return TP


@pytest.mark.parametrize("seed", range(5))
def test_matches_the_original_on_random_scenes(seed):
    rng = random.Random(seed)

    def box():
        # coarse grid, so equal IoUs and duplicate boxes occur
        x, y = rng.randrange(0, 200, 10), rng.randrange(0, 200, 10)
        return [x, y, x + rng.randrange(10, 80, 10), y + rng.randrange(10, 80, 10)]

    for _ in range(300):
        targets = [box() for _ in range(rng.randint(1, 8))]
        pred = [rng.choice(targets) if rng.random() < 0.3 else box() for _ in range(rng.randint(0, 10))]
        np.testing.assert_array_equal(
            refdrone.iou_matrix(pred, targets),
            _bbox_overlaps(np.array(pred).reshape(-1, 4), np.array(targets).reshape(-1, 4)),
        )
        assert refdrone.expression(pred, targets)["tp"] == _original_tp(pred, targets)


def test_score_by_groups_rows():
    rows = [
        {**refdrone.expression([A], [A]), "illumination": "night"},
        {**refdrone.expression([], [A]), "illumination": "night"},
        {**refdrone.expression([B], [B]), "illumination": "day"},
        refdrone.expression([B], [B]),  # no field: left out
    ]
    by = refdrone.score_by(rows, "illumination")
    assert list(by) == ["day", "night"]
    assert by["night"]["n"] == 2 and by["night"]["acc_img"] == 50.0
    assert by["day"] == {"n": 1, "f1_inst": 100.0, "acc_inst": 100.0, "f1_img": 100.0, "acc_img": 100.0}
