import pytest

from skyground_vla import prompts


@pytest.mark.parametrize(
    "text, boxes",
    [
        ('[{"bbox_2d": [10, 20, 30, 40], "label": "car"}]', [[10, 20, 30, 40]]),
        (
            '```json\n[\n {"bbox_2d": [1, 2, 3, 4]},\n {"bbox_2d": [5.5, 6, 7, 8]}\n]\n```',
            [[1, 2, 3, 4], [5.5, 6, 7, 8]],
        ),
        ("[]", []),
        ("```json\n[]\n```", []),
        ('[{"bbox_2d": [1, 2, 3, 4]}, {"bbox_2d": [5, 6,', [[1, 2, 3, 4]]),  # cut off by the token limit
        ("There is no such object in the image.", None),
        ("", None),
    ],
)
def test_parse_boxes(text, boxes):
    assert prompts.parse_boxes(text) == boxes


def test_model_grid_round_trip():
    w, h = 1400, 788
    box = [140.0, 78.8, 700.0, 394.0]
    assert prompts.to_model(box, w, h) == [100, 100, 500, 500]
    assert prompts.from_model(prompts.to_model(box, w, h), w, h) == pytest.approx(box)


def test_from_model_clamps_to_the_image():
    assert prompts.from_model([-5, 0, 1005, 1000], 100, 50) == [0, 0, 100, 50]


def test_messages_hold_the_expression_and_images():
    m = prompts.messages("the red car", 1)
    assert m[0]["content"][0] == {"type": "image"}
    assert '"the red car"' in m[0]["content"][1]["text"]
