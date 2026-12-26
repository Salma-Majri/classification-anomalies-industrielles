import base64
import sys
from io import BytesIO
from pathlib import Path

import pytest
import requests
from PIL import Image
from streamlit.testing.v1 import AppTest

INTERFACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INTERFACE))

import api_client  # noqa: E402
from utils import check_image, decode_gradcam  # noqa: E402


def png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (20, 20), "gray").save(buffer, format="PNG")
    return buffer.getvalue()


class Response:
    def __init__(self, status, body):
        self.status_code, self.body = status, body

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


def test_check_image():
    assert check_image(png()) is None
    for bad in (b"", b"texte", png()[:20], b"0" * (10 * 1024 * 1024 + 1)):
        assert check_image(bad)


def test_decode_gradcam():
    assert decode_gradcam(base64.b64encode(png()).decode()).size == (20, 20)
    assert decode_gradcam("pas du base64 !") is None


@pytest.mark.parametrize("response, expected", [
    (Response(415, {"detail": "Format non accepté"}), "415"),
    (Response(422, {"detail": [{"msg": "Field required"}]}), "Field required"),
    (Response(200, ValueError()), "illisible"),
    (Response(200, {}), "incomplète"),
])
def test_api_errors(monkeypatch, response, expected):
    monkeypatch.setattr(requests, "request", lambda *a, **k: response)
    with pytest.raises(api_client.ApiError, match=expected):
        api_client.health()


@pytest.mark.parametrize("error", [requests.ConnectionError, requests.Timeout])
def test_app_survives_without_api(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error()

    monkeypatch.setattr(requests, "request", fail)
    app = AppTest.from_file(str(INTERFACE / "main.py"), default_timeout=30).run()
    assert not app.exception
    assert app.sidebar.error
