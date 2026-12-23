"""SQLite persistence for prediction metadata (never raw uploaded images)."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import sqlite3

from .schemas import HistoryItem, PredictionResult


class PredictionRepository:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
                    probabilities TEXT NOT NULL,
                    processing_time_ms REAL NOT NULL CHECK (processing_time_ms >= 0),
                    gradcam_status TEXT NOT NULL
                )
                """
            )

    def check(self) -> None:
        with self.connect() as connection:
            connection.execute("SELECT 1 FROM predictions LIMIT 1").fetchall()

    def save(self, filename: str, prediction: PredictionResult) -> HistoryItem:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions (
                    filename, timestamp, predicted_class, confidence,
                    probabilities, processing_time_ms, gradcam_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename, timestamp, prediction.predicted_class, prediction.confidence,
                    json.dumps(prediction.probabilities), prediction.processing_time_ms,
                    prediction.gradcam_status,
                ),
            )
            item_id = cursor.lastrowid
        return HistoryItem(
            id=item_id, filename=filename, timestamp=timestamp,
            **prediction.model_dump(include={
                "predicted_class", "confidence", "probabilities", "processing_time_ms",
                "gradcam_status",
            }),
        )

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> HistoryItem:
        values = dict(row)
        values["probabilities"] = json.loads(values["probabilities"])
        return HistoryItem(**values)

    def history(self, limit: int, offset: int) -> tuple[int, list[HistoryItem]]:
        with self.connect() as connection:
            connection.execute("BEGIN")
            total = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            rows = connection.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return total, [self._row_to_item(row) for row in rows]

    def export_rows(self):
        """Iterate over a consistent snapshot without loading all records in memory."""
        with self.connect() as connection:
            for row in connection.execute("SELECT * FROM predictions ORDER BY id DESC"):
                yield self._row_to_item(row)
