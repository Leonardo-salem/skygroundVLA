import pytest
from PIL import Image

from skyground_vla import serve


def test_encode_decode_round_trip():
    image = Image.new("RGB", (8, 6), (10, 200, 30))
    sample = serve.decode({"expr": "the topmost vehicle", "images": {"rgb": serve.encode_image(image)}}, ("rgb",))
    assert sample["expr"] == "the topmost vehicle"
    assert sample["sensors"]["rgb"].size == (8, 6)
    assert sample["sensors"]["rgb"].getpixel((0, 0)) == (10, 200, 30)


def test_decode_rejects_missing_sensor():
    with pytest.raises(ValueError):
        serve.decode({"expr": "x", "images": {"rgb": ""}}, ("rgb", "tir"))


def test_load_images_takes_images_in_memory():
    from skyground_vla import inference

    image = Image.new("RGB", (4, 4), (1, 2, 3))
    (out,) = inference.load_images({"sensors": {"rgb": image}}, ("rgb",))
    assert out.getpixel((0, 0)) == (1, 2, 3)
