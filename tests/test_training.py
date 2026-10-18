import pytest


@pytest.mark.data
def test_collate_answer_does_not_depend_on_scale():
    from skyground_vla import data, inference, training

    processor = inference.load_processor("Qwen/Qwen3.5-4B", 6_000_000)
    sample = next(s for s in data.load("refdrone", "val") if len(s["targets"]) >= 2)
    one, two = training.collate([sample], processor, 1.0), training.collate([sample], processor, 2.0)

    def answer(inputs):
        return inputs["labels"][inputs["labels"] != -100].tolist()

    assert answer(one) == answer(two)
    assert two["image_grid_thw"].prod() > 3 * one["image_grid_thw"].prod()
