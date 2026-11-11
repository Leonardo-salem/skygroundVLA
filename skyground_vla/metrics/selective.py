"""Selective answering (#75): the model answers when it is confident enough and asks the operator otherwise. Scored
as accuracy against coverage (the share of questions answered), answering the most confident first.
"""

import math

KINDS = ("mean", "min")
COVERAGES = (0.5, 0.8, 0.9)


def confidence(token_logprobs: list[float], kind: str) -> float:
    """The answer's confidence from its tokens: their geometric mean probability, or the least sure token's."""
    if not token_logprobs:
        return 0.0
    if kind == "mean":
        return math.exp(sum(token_logprobs) / len(token_logprobs))
    if kind == "min":
        return math.exp(min(token_logprobs))
    raise ValueError(f"unknown confidence: {kind}")


def risk_coverage(conf: list[float], correct: list[bool], target: float = 0.95) -> dict:
    """AURC (mean error over every coverage, in percent; lower is better), accuracy at fixed coverages, and the lowest
    threshold whose answered questions are at least `target` right, with the coverage it gives (None if none is)."""
    n = len(conf)
    if n != len(correct):
        raise ValueError("conf and correct differ in length")
    order = sorted(range(n), key=lambda i: -conf[i])
    acc, right = [], 0
    for k, i in enumerate(order, 1):
        right += correct[i]
        acc.append(right / k)
    out = {"n": n, "acc": round(100 * acc[-1], 2), "aurc": round(100 * sum(1 - a for a in acc) / n, 2)}
    for c in COVERAGES:
        out[f"acc_at_{round(100 * c)}"] = round(100 * acc[max(1, math.ceil(c * n)) - 1], 2)
    # A threshold answers every question at or above it, so only the last of a run of equal confidences counts.
    ok = [k for k in range(n) if acc[k] >= target and (k == n - 1 or conf[order[k + 1]] < conf[order[k]])]
    k = max(ok, default=None)
    out["threshold"] = None if k is None else conf[order[k]]
    out["coverage_at_target"] = 0.0 if k is None else round(100 * (k + 1) / n, 2)
    return out
