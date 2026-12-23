"""Typed JSON response contracts for the Streamlit client."""

from typing import Literal

from pydantic import BaseModel, Field

ClassName = Literal["normal", "defaut_superficiel", "defaut_critique"]
GradcamStatus = Literal["available", "disabled", "unavailable"]
NOTICE = (
    "Prédiction produite par une intelligence artificielle. "
    "Le score de confiance n'est pas une garantie de fiabilité. "
    "Certains défauts critiques peuvent être classés normaux."
)
GRADCAM_NOTICE = "Zones ayant influencé la décision, pas une localisation certaine du défaut."


class PredictionResult(BaseModel):
    predicted_class: ClassName
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[ClassName, float]
    processing_time_ms: float = Field(ge=0)
    gradcam: str | None = Field(default=None, description="Image PNG encodée en base64, sans préfixe.")
    gradcam_status: GradcamStatus
    gradcam_message: str = GRADCAM_NOTICE
    message: str = NOTICE


class PredictionResponse(PredictionResult):
    id: int
    filename: str
    timestamp: str


class HistoryItem(BaseModel):
    id: int
    filename: str
    timestamp: str
    predicted_class: ClassName
    confidence: float
    probabilities: dict[ClassName, float]
    processing_time_ms: float
    gradcam_status: GradcamStatus


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[HistoryItem]
