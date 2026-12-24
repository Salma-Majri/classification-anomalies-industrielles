import json

import numpy as np
from PIL import Image
import pytest

from backend.model_service import ModelService, read_model_info
from backend.settings import Settings


class FakeModel:
    def __init__(self, output):
        self.output = np.asarray(output)

    def __call__(self, batch, training=False):
        assert not training
        return self.output


@pytest.fixture
def image():
    return Image.new("RGB", (12, 12))


@pytest.fixture(autouse=True)
def stub_preprocessing(monkeypatch):
    monkeypatch.setattr("backend.model_service.preprocess_image", lambda image: None)


def test_model_metadata_contract():
    info = read_model_info(Settings().model_info_path)
    assert info["classes"] == ["normal", "defaut_superficiel", "defaut_critique"]


def test_invalid_class_order(tmp_path):
    path = tmp_path / "model_info.json"
    info = read_model_info(Settings().model_info_path)
    info["classes"].reverse()
    path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="class order"):
        read_model_info(path)


def test_prediction_probabilities(image):
    service = ModelService(FakeModel([[0.1, 0.2, 0.7]]), {})
    result = service.predict(image, include_gradcam=False)
    assert result.predicted_class == "defaut_critique"
    assert result.confidence == pytest.approx(0.7)
    assert sum(result.probabilities.values()) == pytest.approx(1)
    assert result.processing_time_ms >= 0
    assert result.gradcam_status == "disabled"


@pytest.mark.parametrize("bad", [[[0.1, 0.2]], [[0.3, 0.3, 0.3]], [[0, 0.5, float("nan")]], [[-0.1, 0.6, 0.5]]])
def test_reject_invalid_model_outputs(image, bad):
    with pytest.raises(RuntimeError):
        ModelService(FakeModel(bad), {}).predict(image, include_gradcam=False)


def test_gradcam_failure_preserves_prediction(monkeypatch, image):
    def fail(*args):
        raise RuntimeError("Grad-CAM unavailable")

    monkeypatch.setattr("backend.model_service.encode_gradcam", fail)
    result = ModelService(FakeModel([[0.8, 0.1, 0.1]]), {}).predict(image)
    assert result.predicted_class == "normal"
    assert result.gradcam_status == "unavailable"
    assert result.gradcam is None
