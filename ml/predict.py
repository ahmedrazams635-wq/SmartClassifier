"""Load the saved model/vectorizer/label-encoder and expose a prediction
function usable both by the API layer and by scripts/tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np

from ml import config
from ml.preprocessing import clean_batch


class ModelNotLoadedError(RuntimeError):
    """Raised when prediction is attempted before a model has been loaded,
    or when the saved artifacts are missing/corrupted."""


@dataclass
class Prediction:
    text: str
    category: str
    confidence: float | None


class TextClassifier:
    """Thin wrapper around the saved TF-IDF + classifier pipeline.

    Loading is explicit (via `load()` or `from_disk()`) rather than at
    import time, so the API layer can control startup behavior and so
    tests can construct a classifier around an in-memory model without
    touching disk.
    """

    def __init__(self, model, vectorizer, label_encoder) -> None:
        self._model = model
        self._vectorizer = vectorizer
        self._label_encoder = label_encoder

    @classmethod
    def from_disk(cls) -> TextClassifier:
        missing = [
            p
            for p in (config.MODEL_PATH, config.VECTORIZER_PATH, config.LABEL_ENCODER_PATH)
            if not p.exists()
        ]
        if missing:
            names = ", ".join(str(p) for p in missing)
            raise ModelNotLoadedError(
                f"Model artifacts not found: {names}. Run `python train.py` first."
            )
        try:
            model = joblib.load(config.MODEL_PATH)
            vectorizer = joblib.load(config.VECTORIZER_PATH)
            label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
        except Exception as exc:  # corrupted/unreadable artifact
            raise ModelNotLoadedError(f"Failed to load model artifacts: {exc}") from exc
        return cls(model, vectorizer, label_encoder)

    def _confidence_scores(self, X) -> np.ndarray | None:
        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X)
        if hasattr(self._model, "decision_function"):
            scores = self._model.decision_function(X)
            scores = np.atleast_2d(scores)
            # decision_function for a binary problem returns a single column;
            # for >2 classes it returns one column per class already.
            if scores.shape[1] == 1:
                scores = np.hstack([-scores, scores])
            exp = np.exp(scores - scores.max(axis=1, keepdims=True))
            return exp / exp.sum(axis=1, keepdims=True)
        return None

    def predict(self, texts: list[str]) -> list[Prediction]:
        if not isinstance(texts, list) or len(texts) == 0:
            raise ValueError("texts must be a non-empty list of strings")

        cleaned = []
        for t in texts:
            if not isinstance(t, str) or not t.strip():
                raise ValueError("each text must be a non-empty string")
            cleaned.append(t)

        processed = clean_batch(cleaned)
        X = self._vectorizer.transform(processed)
        pred_indices = self._model.predict(X)
        categories = self._label_encoder.inverse_transform(pred_indices)

        proba = self._confidence_scores(X)

        predictions = []
        for i, (original, category) in enumerate(zip(cleaned, categories, strict=True)):
            confidence = float(proba[i, pred_indices[i]]) if proba is not None else None
            predictions.append(Prediction(text=original, category=str(category), confidence=confidence))
        return predictions

    def predict_one(self, text: str) -> Prediction:
        return self.predict([text])[0]
