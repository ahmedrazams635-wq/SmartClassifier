"""Pydantic request/response models for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

MAX_BATCH_SIZE = 100


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw text to classify.")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return v


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)

    @field_validator("texts")
    @classmethod
    def no_blank_entries(cls, v: list[str]) -> list[str]:
        if any(not t.strip() for t in v):
            raise ValueError("texts must not contain empty or whitespace-only strings")
        return v


class PredictionResult(BaseModel):
    text: str
    category: str
    confidence: float | None = Field(
        None, description="Model confidence in [0, 1] for the predicted category, when available."
    )


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResult]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    best_model: str | None = None
    class_names: list[str] | None = None
