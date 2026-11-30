"""FastAPI application exposing the SmartClassifier model.

Endpoints:
    GET  /health           -- health check, reports whether the model loaded
    POST /predict           -- classify a single piece of text
    POST /predict/batch      -- classify a list of texts in one call

Run with:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

from app.logging_config import configure_logging
from app.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    HealthResponse,
    PredictionResult,
    PredictRequest,
)
from ml import config
from ml.predict import ModelNotLoadedError, TextClassifier

configure_logging()
logger = logging.getLogger(__name__)

_state: dict = {"classifier": None, "metadata": None}


def _load_model() -> None:
    try:
        _state["classifier"] = TextClassifier.from_disk()
        if config.METADATA_PATH.exists():
            with config.METADATA_PATH.open(encoding="utf-8") as f:
                _state["metadata"] = json.load(f)
        logger.info("Model loaded successfully.")
    except ModelNotLoadedError as exc:
        # The app still starts so /health can report the problem instead of
        # crashing the whole process -- useful for container orchestration
        # and for a clear error instead of a connection failure.
        _state["classifier"] = None
        logger.error("Model failed to load: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(
    title="SmartClassifier API",
    description="Text classification service: TF-IDF features + a linear classifier.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_classifier() -> TextClassifier:
    classifier = _state["classifier"]
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Run `python train.py` to produce model artifacts, then restart the API.",
        )
    return classifier


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    classifier = _state["classifier"]
    metadata = _state["metadata"] or {}
    return HealthResponse(
        status="ok" if classifier is not None else "degraded",
        model_loaded=classifier is not None,
        best_model=metadata.get("best_model"),
        class_names=metadata.get("class_names"),
    )


@app.post("/predict", response_model=PredictionResult)
def predict(payload: PredictRequest) -> PredictionResult:
    classifier = get_classifier()
    try:
        result = classifier.predict_one(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return PredictionResult(text=result.text, category=result.category, confidence=result.confidence)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictionResponse:
    classifier = get_classifier()
    try:
        results = classifier.predict(payload.texts)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return BatchPredictionResponse(
        predictions=[
            PredictionResult(text=r.text, category=r.category, confidence=r.confidence) for r in results
        ]
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):  # pragma: no cover - defensive catch-all
    logger.exception("Unhandled error while processing %s %s", request.method, request.url)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error."},
    )
