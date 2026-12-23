"""Adapter for the Grad-CAM++ implementation supplied by Salma."""

from base64 import b64encode
from io import BytesIO
import math


def encode_gradcam(model, image, predicted_index: int, confidence: float) -> str:
    # Grad-CAM returns an overlay, the class index and its probability.
    from .gradcam import gradcam

    overlay, index, probability = gradcam(model, image, classe=predicted_index)
    if int(index) != predicted_index or not math.isclose(
        probability, confidence, rel_tol=1e-3, abs_tol=1e-4
    ):
        raise RuntimeError("Grad-CAM and prediction do not agree.")
    # Bound the JSON payload while preserving the original image aspect ratio.
    overlay = overlay.copy()
    overlay.thumbnail((1024, 1024))
    buffer = BytesIO()
    overlay.convert("RGB").save(buffer, format="PNG")
    return b64encode(buffer.getvalue()).decode("ascii")
