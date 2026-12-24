from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from backend.preprocessing import decode_image, ImageValidationError, preprocess_image
from backend.settings import Settings


def image_bytes(mode="RGB", image_format="PNG", size=(12, 9)):
    buffer = BytesIO()
    Image.new(mode, size).save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_rgb_conversion(mode):
    image = decode_image(image_bytes(mode), Settings())
    assert image.mode == "RGB"
    assert image.size == (12, 9)


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP"])
def test_supported_formats(image_format):
    assert decode_image(image_bytes(image_format=image_format), Settings()).mode == "RGB"


@pytest.mark.parametrize("data,status", [(b"", 422), (b"not an image", 422)])
def test_invalid_image(data, status):
    with pytest.raises(ImageValidationError) as error:
        decode_image(data, Settings())
    assert error.value.status_code == status


def test_unsupported_image_format():
    with pytest.raises(ImageValidationError) as error:
        decode_image(image_bytes(image_format="GIF"), Settings())
    assert error.value.status_code == 415


def test_upload_size_limit():
    with pytest.raises(ImageValidationError) as error:
        decode_image(image_bytes(), replace(Settings(), max_upload_bytes=1))
    assert error.value.status_code == 413


def test_pixel_limit():
    with pytest.raises(ImageValidationError) as error:
        decode_image(image_bytes(size=(100, 100)), replace(Settings(), max_image_pixels=100))
    assert error.value.status_code == 413


def test_preprocessing_does_not_normalize():
    pytest.importorskip("tensorflow")
    batch = preprocess_image(Image.new("RGB", (10, 10), (255, 127, 0))).numpy()
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    np.testing.assert_allclose(batch[0, 100, 100], [255, 127, 0], atol=1e-4)
