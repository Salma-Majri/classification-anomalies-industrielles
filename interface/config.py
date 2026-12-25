"""Configuration de l'interface."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv("ANOMALY_API_URL", "http://127.0.0.1:8000").rstrip("/")
ASSETS = Path(__file__).resolve().parent / "assets"
CONFUSION_MATRIX = ROOT / "results" / "confusion_matrix.png"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000

CLASSES = {
    "normal": {"label": "Normal", "color": "#2E7D32",
               "advice": "Aucun défaut n'a été reconnu. Cela ne garantit pas l'absence d'un défaut critique."},
    "defaut_superficiel": {"label": "Défaut superficiel", "color": "#E67E00",
                           "advice": "Un défaut d'aspect (rayure ou couleur) semble présent. Contrôlez la pièce."},
    "defaut_critique": {"label": "Défaut critique", "color": "#C62828",
                        "advice": "La pièce semble pliée ou retournée. Isolez-la et faites-la vérifier."},
}
