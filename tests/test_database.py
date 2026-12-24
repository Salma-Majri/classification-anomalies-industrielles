from backend.database import PredictionRepository
from backend.schemas import PredictionResult


def prediction():
    return PredictionResult(
        predicted_class="normal", confidence=0.8,
        probabilities={"normal": 0.8, "defaut_superficiel": 0.1, "defaut_critique": 0.1},
        processing_time_ms=10, gradcam_status="disabled",
    )


def test_database_persistence_and_pagination(tmp_path):
    database_path = tmp_path / "history.sqlite3"
    repo = PredictionRepository(database_path)
    repo.initialize()
    repo.initialize()
    first = repo.save("first.png", prediction())
    second = repo.save("second.png", prediction())

    # Re-open the same database, as the server would after a restart.
    reopened = PredictionRepository(database_path)
    total, items = reopened.history(1, 0)
    assert total == 2 and items[0].id == second.id
    assert reopened.history(1, 1)[1][0].id == first.id
    assert items[0].probabilities["normal"] == 0.8
    assert [item.id for item in reopened.export_rows()] == [second.id, first.id]
