import pytest

from skyground_vla import data


def test_unknown_dataset_is_an_error():
    with pytest.raises(ValueError, match="unknown dataset"):
        data.load("nope", "val")


def test_dagger_datasets_add_their_rounds(monkeypatch):
    from skyground_vla.data import d6expert

    seen = []
    monkeypatch.setattr(d6expert, "load", lambda split, runs: seen.append(runs) or [])
    data.load("d6dagger", "train")
    data.load("d6dagger2", "train")
    assert seen == [d6expert.RUNS + ("dagger/r1",), d6expert.RUNS + ("dagger/r1", "dagger/r2")]
