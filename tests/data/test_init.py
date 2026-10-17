import pytest

from skyground_vla import data


def test_unknown_dataset_is_an_error():
    with pytest.raises(ValueError, match="unknown dataset"):
        data.load("nope", "val")
