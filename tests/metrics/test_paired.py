import pytest

from skyground_vla.metrics.paired import mcnemar


def test_identical_models():
    assert mcnemar([True, False, True], [True, False, True]) == {"only_a": 0, "only_b": 0, "p": 1.0}


def test_exact_binomial_p():
    # 10 discordant pairs split 9 / 1: p = 2 * (1 + 10) / 2**10
    a = [True] * 9 + [False] + [True] * 5
    b = [False] * 9 + [True] + [True] * 5
    r = mcnemar(a, b)
    assert (r["only_a"], r["only_b"]) == (9, 1)
    assert r["p"] == pytest.approx(22 / 1024)


def test_symmetric_and_capped_at_one():
    a, b = [True, False, True, False], [False, True, False, True]
    assert mcnemar(a, b)["p"] == mcnemar(b, a)["p"] == 1.0


def test_lengths_must_match():
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])
