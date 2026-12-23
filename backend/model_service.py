"""Load and validate the team model once, then serve inference requests."""

from pathlib import Path
from threading import Lock
import json
import logging
from time import perf_counter

import numpy as np

from .explainability import encode_gradcam
from .preprocessing import preprocess_image
from .schemas import GRADCAM_NOTICE, PredictionResult

from .settings import CLASSES, IMAGE_SIZE, Settings


def read_model_info(path: Path) -> dict:
    info = json.loads(path.read_text(encoding="utf-8"))
    if tuple(info.get("classes", ())) != CLASSES:
        raise ValueError("Unexpected class order in model_info.json")
    if info.get("taille_entree") != [*IMAGE_SIZE, 3]:
        raise ValueError("Unexpected input shape in model_info.json")
    return info


logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self, model, info: dict):
        self.model = model
        self.info = info
        self.lock = Lock()

    @classmethod
    def load(cls, settings: Settings):
        import keras
        import tensorflow as tf

        info = read_model_info(settings.model_info_path)
        expected = f"TensorFlow {tf.__version__} / Keras {keras.__version__}"
        if info.get("framework") != expected:
            raise RuntimeError(
                f"Incompatible runtime: {expected}. Expected {info.get('framework')}."
            )

        model = keras.models.load_model(str(settings.model_path), compile=False)
        if tuple(model.input_shape[1:]) != (*IMAGE_SIZE, 3):
            raise ValueError(f"Unexpected model input: {model.input_shape}")
        if tuple(model.output_shape[1:]) != (len(CLASSES),):
            raise ValueError(f"Unexpected model output: {model.output_shape}")
        return cls(model, info)

    def predict(self, image, include_gradcam: bool = True) -> PredictionResult:
        """Classify one RGB image; execute inference in a single critical section."""
        start = perf_counter()
        with self.lock:
            batch = preprocess_image(image)
            output = np.asarray(self.model(batch, training=False), dtype=np.float64)
            if output.shape != (1, len(CLASSES)):
                raise RuntimeError(f"Unexpected prediction shape: {output.shape}")
            scores = output[0]
            if (
                not np.isfinite(scores).all()
                or np.any(scores < 0)
                or np.any(scores > 1)
                or not np.isclose(scores.sum(), 1.0, atol=1e-4)
            ):
                raise RuntimeError("Model output is not a valid probability distribution.")
            index = int(np.argmax(scores))
            overlay = None
            status = "disabled"
            explanation = GRADCAM_NOTICE
            if include_gradcam:
                try:
                    overlay = encode_gradcam(self.model, image, index, float(scores[index]))
                    status = "available"
                except Exception:
                    logger.exception("Grad-CAM generation failed")
                    status = "unavailable"
                    explanation = "Carte de chaleur indisponible pour cette prédiction."

        return PredictionResult(
            predicted_class=CLASSES[index],
            confidence=float(scores[index]),
            probabilities=dict(zip(CLASSES, map(float, scores))),
            processing_time_ms=round((perf_counter() - start) * 1000, 3),
            gradcam=overlay,
            gradcam_status=status,
            gradcam_message=explanation,
        )
