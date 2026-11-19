import json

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


def test_plain_answer_is_in_reading_order():
    w, h = 1000, 1000
    targets = [[600, 500, 700, 600], [100, 500, 200, 600], [400, 100, 450, 150]]
    assert prompts.answer_text(targets, w, h) == "400 100 450 150; 100 500 200 600; 600 500 700 600"
    assert prompts.answer_text([], w, h) == "none"


def test_plain_round_trip():
    w, h = 1400, 788
    targets = [[140.0, 78.8, 700.0, 394.0], [14.0, 7.88, 28.0, 15.76]]
    boxes = prompts.parse_plain(prompts.answer_text(targets, w, h))
    expected = sorted(targets, key=lambda b: (b[1], b[0]))
    assert sum((prompts.from_model(b, w, h) for b in boxes), []) == pytest.approx(sum(expected, []))
    assert prompts.parse_plain(prompts.answer_text([], w, h)) == []


@pytest.mark.parametrize("text", ["", "1 2 3", "1 2 3 4;", "1 2 3 4; 5 6 7", "none of them", "[1, 2, 3, 4]"])
def test_parse_plain_rejects_malformed(text):
    assert prompts.parse_plain(text) is None


def test_json_round_trip():
    w, h = 1400, 788
    targets = [[140.0, 78.8, 700.0, 394.0]]
    text = json.dumps([{"bbox_2d": prompts.to_model(b, w, h)} for b in targets])
    boxes = prompts.parse_boxes(text)
    assert sum((prompts.from_model(b, w, h) for b in boxes), []) == pytest.approx(sum(targets, []))
    assert prompts.parse_boxes(json.dumps([])) == []


def test_boxes_in_pixels_use_the_given_size():
    # the same answer means the same place in the image, whatever size the model saw
    [box] = prompts.boxes_in_pixels("100 200 300 400", "plain", 1400, 788)
    assert box == pytest.approx([140, 157.6, 420, 315.2])
    assert prompts.boxes_in_pixels("none", "plain", 1400, 788) == []
    assert prompts.boxes_in_pixels("1 2 3", "plain", 1400, 788) is None
    assert prompts.boxes_in_pixels('[{"bbox_2d": [0, 0, 1000, 1000]}]', "json", 960, 540) == [[0, 0, 960, 540]]


def test_one_image_prompts_are_unchanged():
    # the text the D1 models were trained and scored with
    json_text = prompts.messages("the red car", 1, "json")[0]["content"][1]["text"]
    plain_text = prompts.messages("the red car", 1, "plain")[0]["content"][1]["text"]
    assert json_text == (
        'Locate every object described by: "the red car". Reply with only a JSON list with one '
        '{"bbox_2d": [x1, y1, x2, y2]} per matching object, or [] if nothing matches.'
    )
    assert plain_text == (
        'Locate every object described by: "the red car". Reply with only the boxes as "x1 y1 x2 y2; x1 y1 x2 y2", or none.'
    )


def test_two_image_prompt_names_both_images_and_the_box_frame():
    m = prompts.messages("the leftmost truck", 2, "plain")[0]["content"]
    assert m[:2] == [{"type": "image"}, {"type": "image"}]
    text = m[2]["text"]
    assert text.startswith("Image 1 is an RGB image and image 2 is a thermal infrared image")
    assert "The boxes refer to image 1." in text and '"the leftmost truck"' in text


def test_thermoground_prompts_match_phase1():
    # thermoground v1.0-phase1, thermoground/prompts.py: RGB and RGBT, as its adapters were trained
    one = prompts.messages("the red car", 1, "thermoground")[0]["content"]
    two = prompts.messages("the red car", 2, "thermoground")[0]["content"]
    assert one[1]["text"] == 'Locate the object described by: "the red car". Reply with only the bounding box as JSON.'
    assert two[2]["text"] == (
        "Image 1 is an RGB image and image 2 is a thermal infrared image of the same scene. "
        'Locate the object described by: "the red car". The bounding box refers to image 1. '
        "Reply with only the bounding box as JSON."
    )
    assert prompts.boxes_in_pixels('{"bbox_2d": [100, 200, 300, 400]}', "thermoground", 1000, 500) == [
        [100, 100, 300, 200]
    ]


def test_fly_question_holds_instruction_pose_and_history():
    sample = {
        "expr": "Fly to the green car and stop right above it.",
        "history": ["forward", "stop"],
        "pose": {"height": 39.6, "forward": -12.4, "right": 30.2, "speed": (4.94, -0.04, 0.0)},
    }
    (msg,) = prompts.fly_messages(sample, 2)
    assert [c["type"] for c in msg["content"]] == ["image", "image", "text"]
    text = msg["content"][-1]["text"]
    assert "Instruction: Fly to the green car and stop right above it." in text
    assert "Height: 40 m above the ground. Position: -12 m forward and 30 m right of the start." in text
    assert "Speed: 4.9 m/s forward, -0.0 m/s right, 0.0 m/s down." in text
    assert "Last actions: forward, stop." in text
    assert text.endswith("stop or finished.")
    assert prompts.TWO_IMAGES not in text and prompts.FLY_TWO_IMAGES in text
    (one,) = prompts.fly_messages({**sample, "history": []}, 1)
    assert "Last actions: none." in one["content"][-1]["text"]


@pytest.mark.parametrize(
    "text, word",
    [
        ("forward", "forward"),
        (" Down.\n", "down"),
        ("yaw left", "yaw_left"),
        ("finished", "finished"),
        ("forward, then down", None),
        ('{"action": "forward"}', None),
        ("", None),
    ],
)
def test_parse_word(text, word):
    assert prompts.parse_word(text) == word
