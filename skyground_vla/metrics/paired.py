"""Paired comparison of two models on the same samples."""

from math import comb


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test on per-sample correctness of two models (same samples, same order)."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0
    return {"only_a": only_a, "only_b": only_b, "p": p}
