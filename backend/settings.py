"""Central configuration; paths are independent of the working directory."""

from dataclasses import dataclass, field
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("normal", "defaut_superficiel", "defaut_critique")
IMAGE_SIZE = (224, 224)
SUPPORTED_FORMATS = frozenset({"PNG", "JPEG", "WEBP"})


@dataclass(frozen=True)
class Settings:
    model_path: Path = ROOT / "models" / "best_model.keras"
    model_info_path: Path = ROOT / "models" / "model_info.json"
    database_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("ANOMALY_DB_PATH", str(ROOT / "backend" / "storage" / "history.sqlite3"))
        ).resolve()
    )
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 16_000_000
