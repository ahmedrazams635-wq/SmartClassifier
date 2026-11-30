"""Central configuration for dataset, model and artifact paths."""

from __future__ import annotations

from pathlib import Path

# Project root = parent of the ml/ package directory.
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

DATASET_PATH = DATA_DIR / "dataset.csv"

MODEL_PATH = MODELS_DIR / "model.joblib"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
EVALUATION_REPORT_PATH = MODELS_DIR / "evaluation_report.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
