"""Stream a UTF-8 CSV safely, including filenames opened in spreadsheets."""

import csv
from io import StringIO

from .settings import CLASSES


def _spreadsheet_safe(value: str) -> str:
    if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")):
        return "'" + value
    return value


def csv_chunks(rows):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow([
        "id", "timestamp", "filename", "predicted_class", "confidence",
        *CLASSES, "processing_time_ms", "gradcam_status",
    ])
    yield "\ufeff" + buffer.getvalue()
    for row in rows:
        buffer.seek(0)
        buffer.truncate(0)
        writer.writerow([
            row.id, row.timestamp, _spreadsheet_safe(row.filename),
            row.predicted_class, row.confidence,
            *(row.probabilities[name] for name in CLASSES),
            row.processing_time_ms, row.gradcam_status,
        ])
        yield buffer.getvalue()
