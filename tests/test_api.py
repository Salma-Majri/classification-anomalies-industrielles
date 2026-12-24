from dataclasses import replace
from io import BytesIO, StringIO
import csv

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.app import create_app
from backend.schemas import PredictionResult
from backend.settings import Settings
from backend.model_service import read_model_info


class StubService:
    def __init__(self, settings):
        self.info = read_model_info(settings.model_info_path)

    def predict(self, image, include_gradcam):
        assert image.mode == "RGB"
        return PredictionResult(
            predicted_class="normal", confidence=0.9,
            probabilities={"normal": 0.9, "defaut_superficiel": 0.05, "defaut_critique": 0.05},
            processing_time_ms=5, gradcam_status="disabled" if not include_gradcam else "available",
            gradcam="stub" if include_gradcam else None,
        )


def png_bytes():
    buffer = BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def upload(client, data=None, filename="nut.png", **kwargs):
    return client.post(
        "/predict", files={"file": (filename, png_bytes() if data is None else data, "image/png")},
        **kwargs,
    )


@pytest.fixture
def client(tmp_path):
    settings = replace(Settings(), database_path=tmp_path / "history.sqlite3")
    with TestClient(create_app(settings, StubService)) as client:
        yield client


def test_health_and_model_info(client):
    assert client.get("/health").json() == {
        "status": "ok", "model_loaded": True, "database_ready": True,
    }
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["classes"] == ["normal", "defaut_superficiel", "defaut_critique"]


def test_swagger_documentation(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert {"/health", "/model-info", "/predict", "/history", "/history/export"} <= set(schema["paths"])


def test_predict_and_history(client):
    response = upload(client, params={"include_gradcam": "false"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["predicted_class"] == "normal"
    assert body["confidence"] == 0.9
    assert body["filename"] == "nut.png"
    assert body["processing_time_ms"] >= 0
    assert body["gradcam"] is None
    assert body["gradcam_status"] == "disabled"

    history = client.get("/history").json()
    assert history["total"] == 1
    assert history["items"][0]["id"] == body["id"]
    assert "gradcam" not in history["items"][0]


def test_model_loaded_once(tmp_path):
    calls = []

    def factory(settings):
        calls.append(1)
        return StubService(settings)

    with TestClient(create_app(replace(Settings(), database_path=tmp_path / "db"), factory)) as client:
        assert upload(client).status_code == 200
        assert upload(client).status_code == 200
    assert len(calls) == 1


@pytest.mark.parametrize("data,code", [(b"", 422), (b"wrong", 422)])
def test_bad_uploads_do_not_create_history(client, data, code):
    assert upload(client, data=data).status_code == code
    assert client.get("/history").json()["total"] == 0


def test_missing_file(client):
    assert client.post("/predict").status_code == 422


def test_upload_too_large(tmp_path):
    settings = replace(Settings(), database_path=tmp_path / "db", max_upload_bytes=1)
    with TestClient(create_app(settings, StubService)) as client:
        assert upload(client).status_code == 413


def test_unsupported_format(client):
    buffer = BytesIO()
    Image.new("RGB", (10, 10)).save(buffer, format="GIF")
    assert upload(client, data=buffer.getvalue(), filename="bad.gif").status_code == 415


def test_history_pagination_and_validation(client):
    first = upload(client, filename="a.png").json()
    second = upload(client, filename="b.png").json()
    assert client.get("/history?limit=1").json()["items"][0]["id"] == second["id"]
    assert client.get("/history?limit=1&offset=1").json()["items"][0]["id"] == first["id"]
    assert client.get("/history?limit=0").status_code == 422


def test_csv_export(client):
    upload(client, filename="=SUM(1+1).png")
    response = client.get("/history/export")
    assert response.status_code == 200
    assert "predictions.csv" in response.headers["content-disposition"]
    rows = list(csv.DictReader(StringIO(response.content.decode("utf-8-sig"))))
    assert rows[0]["predicted_class"] == "normal"
    assert rows[0]["filename"].startswith("'=")
    assert float(rows[0]["normal"]) == pytest.approx(0.9)


def test_inference_error_is_sanitized(tmp_path):
    class FailingService(StubService):
        def predict(self, image, include_gradcam):
            raise RuntimeError("/private/path/model")

    with TestClient(create_app(replace(Settings(), database_path=tmp_path / "db"), FailingService)) as client:
        response = upload(client)
        assert response.status_code == 500
        assert "private" not in response.text
        assert client.get("/history").json()["total"] == 0
