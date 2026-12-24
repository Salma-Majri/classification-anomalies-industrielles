"""Smoke test using the real model from Salma, not a mock or downloaded weights."""

from base64 import b64decode
from dataclasses import replace
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.app import create_app
from backend.settings import CLASSES, Settings


def test_real_saved_model_and_gradcam(tmp_path):
    pytest.importorskip("tensorflow")
    pytest.importorskip("keras")
    settings = replace(Settings(), database_path=tmp_path / "db.sqlite3")
    # Synthetic input verifies the pipeline only; it is not a test dataset sample.
    image = Image.new("RGB", (160, 160), (150, 140, 130))
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/predict", files={"file": ("synthetic.png", buffer.getvalue(), "image/png")})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["predicted_class"] in CLASSES
        assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-4)
        assert body["confidence"] == max(body["probabilities"].values())
        assert body["gradcam_status"] == "available", body["gradcam_message"]
        overlay = Image.open(BytesIO(b64decode(body["gradcam"])))
        assert overlay.format == "PNG"
        assert overlay.size == image.size
        assert client.get("/history").json()["total"] == 1
