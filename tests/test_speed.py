import pytest

from skyground_vla import speed


def test_summary_medians_and_p90():
    rows = [
        {k: (i + 1) / 1000 for k in speed.STAGES} | {"decode": 0.01 * i, "new_tokens": i + 1, "vis_tokens": 100}
        for i in range(10)
    ]
    s = speed.summary(rows)
    assert s["n"] == 10
    assert s["total"] == {"median_ms": 5.5, "p90_ms": 9.0}  # nearest rank below: the 9th of 10
    assert s["decode_ms_per_token"] == pytest.approx(10.0)  # one token comes with the prefill
    assert s["new_tokens"] == 5.5 and s["vis_tokens"] == 100


def test_summary_of_one_token_answers_does_not_divide_by_zero():
    rows = [{k: 0.1 for k in speed.STAGES} | {"new_tokens": 1, "vis_tokens": 10}]
    assert speed.summary(rows)["decode_ms_per_token"] == 100.0
