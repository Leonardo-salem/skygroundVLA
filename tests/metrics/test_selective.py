import math

import pytest
import torch

from skyground_vla.inference import GreedyLogprobs
from skyground_vla.metrics.selective import confidence, risk_coverage


def test_confidence():
    lp = [math.log(0.9), math.log(0.5)]
    assert confidence(lp, "mean") == pytest.approx(math.sqrt(0.45))
    assert confidence(lp, "min") == pytest.approx(0.5)
    assert confidence([], "mean") == 0.0
    with pytest.raises(ValueError):
        confidence(lp, "max")


def test_perfect_ranking():
    # the two right answers are the most confident: no error until coverage passes one half
    r = risk_coverage([0.9, 0.8, 0.3, 0.2], [True, True, False, False], target=0.95)
    assert r["acc"] == 50.0 and r["acc_at_50"] == 100.0
    assert r["aurc"] == pytest.approx(100 * (0 + 0 + 1 / 3 + 1 / 2) / 4, abs=0.01)
    assert r["threshold"] == 0.8 and r["coverage_at_target"] == 50.0


def test_no_threshold_reaches_the_target():
    r = risk_coverage([0.9, 0.8], [False, True])
    assert r["threshold"] is None and r["coverage_at_target"] == 0.0


def test_ties_are_answered_together():
    # 0.8 twice: a threshold of 0.8 answers both, and one of them is wrong
    r = risk_coverage([0.9, 0.8, 0.8], [True, True, False], target=0.95)
    assert r["threshold"] == 0.9 and r["coverage_at_target"] == pytest.approx(33.33)


def test_lengths_must_match():
    with pytest.raises(ValueError):
        risk_coverage([0.5], [True, False])


def test_greedy_logprobs_keeps_the_chosen_token():
    rec = GreedyLogprobs()
    scores = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    assert torch.equal(rec(None, scores), scores)
    want = torch.log_softmax(scores, -1).max(-1).values
    assert torch.allclose(rec.steps[0], want)
