"""FastAPI application for industrial anomaly classification."""

from contextlib import asynccontextmanager
import logging
from pathlib import PurePosixPath
from time import perf_counter

import sqlite3

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from .csv_export import csv_chunks
from .database import PredictionRepository
from .model_service import ModelService
from .preprocessing import decode_image, ImageValidationError
from .schemas import HistoryResponse, PredictionResponse
from .settings import Settings

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, service_factory=None) -> FastAPI:
    """Application factory; injectable services allow isolated API tests."""
    settings = settings or Settings()
    service_factory = service_factory or ModelService.load

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        # Fail startup if the model or database is unavailable.
        application.state.model_service = await run_in_threadpool(service_factory, settings)
        repository = PredictionRepository(settings.database_path)
        await run_in_threadpool(repository.initialize)
        application.state.repository = repository
        logger.info("Model loaded and prediction history ready")
        yield
        application.state.model_service = None

    application = FastAPI(
        title="Industrial Anomaly Classification API",
        description=(
            "Prototype pédagogique de classification d'écrous métalliques. "
            "Les résultats doivent être interprétés avec prudence."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health", tags=["Service"])
    def health(request: Request):
        """Check model and SQLite readiness."""
        if getattr(request.app.state, "model_service", None) is None:
            raise HTTPException(status_code=503, detail="Modèle indisponible.")
        try:
            request.app.state.repository.check()
        except sqlite3.Error as exc:
            logger.exception("Database health check failed")
            raise HTTPException(status_code=503, detail="Historique indisponible.") from exc
        return {"status": "ok", "model_loaded": True, "database_ready": True}

    @application.get("/model-info", tags=["Service"])
    def model_info(request: Request):
        """Return Salma's saved model metadata and test metrics."""
        return request.app.state.model_service.info

    @application.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
    async def predict(request: Request, file: UploadFile = File(...), include_gradcam: bool = True):
        """Upload a PNG, JPEG or WEBP; return classification probabilities."""
        start = perf_counter()
        try:
            data = await file.read(settings.max_upload_bytes + 1)
        finally:
            await file.close()

        try:
            image = await run_in_threadpool(decode_image, data, settings)
        except ImageValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        try:
            prediction = await run_in_threadpool(
                request.app.state.model_service.predict, image, include_gradcam
            )
        except Exception as exc:
            logger.exception("Prediction failed")
            raise HTTPException(status_code=500, detail="La prédiction a échoué.") from exc
        prediction = prediction.model_copy(update={
            "processing_time_ms": round((perf_counter() - start) * 1000, 3)
        })
        # Store only the basename, not a user-supplied filesystem path.
        filename = PurePosixPath((file.filename or "image").replace(chr(92), "/")).name[:255] or "image"
        try:
            record = await run_in_threadpool(
                request.app.state.repository.save, filename, prediction
            )
        except sqlite3.Error as exc:
            logger.exception("Prediction persistence failed")
            raise HTTPException(status_code=503, detail="Historique indisponible.") from exc
        return PredictionResponse(
            **prediction.model_dump(), id=record.id, filename=record.filename,
            timestamp=record.timestamp
        )

    @application.get("/history", response_model=HistoryResponse, tags=["History"])
    def history(request: Request, limit: int = Query(20, ge=1, le=100),
                offset: int = Query(0, ge=0)):
        """List recent predictions, newest first, with pagination."""
        try:
            total, items = request.app.state.repository.history(limit, offset)
        except sqlite3.Error as exc:
            logger.exception("History query failed")
            raise HTTPException(status_code=503, detail="Historique indisponible.") from exc
        return HistoryResponse(total=total, limit=limit, offset=offset, items=items)

    @application.get("/history/export", tags=["History"])
    def export_history(request: Request):
        """Export prediction history as a downloadable CSV."""
        repository = request.app.state.repository
        try:
            repository.check()
        except sqlite3.Error as exc:
            logger.exception("History export unavailable")
            raise HTTPException(status_code=503, detail="Historique indisponible.") from exc
        return StreamingResponse(
            csv_chunks(repository.export_rows()), media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="predictions.csv"'},
        )

    return application


app = create_app()
