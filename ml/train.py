"""Training pipeline: load data, preprocess, vectorize, compare models, save
the best one.

Usage:
    python train.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import config  # noqa: E402
from ml.data import load_dataset  # noqa: E402
from ml.evaluate import evaluate_predictions  # noqa: E402
from ml.preprocessing import build_vectorizer, clean_batch  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CANDIDATE_MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE),
    "linear_svm": LinearSVC(random_state=config.RANDOM_STATE),
    "multinomial_naive_bayes": MultinomialNB(),
}


def run_training() -> dict:
    """Train and compare candidate models, save the best pipeline, and
    return a report dict describing what was done (also written to
    models/evaluation_report.json).
    """
    t0 = time.time()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dataset from %s", config.DATASET_PATH)
    df = load_dataset(config.DATASET_PATH)
    logger.info("Loaded %d rows across %d categories", len(df), df["label"].nunique())

    texts = clean_batch(df["text"].tolist())
    labels = df["label"].tolist()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)
    class_names = list(label_encoder.classes_)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    logger.info("Train/test split: %d train rows, %d test rows", len(X_train_text), len(X_test_text))

    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    results = {}
    for name, model in CANDIDATE_MODELS.items():
        logger.info("Training candidate model: %s", name)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred, labels=list(range(len(class_names))))
        metrics["label_names"] = class_names
        results[name] = metrics
        logger.info(
            "%s -> accuracy=%.4f f1_macro=%.4f",
            name,
            metrics["accuracy"],
            metrics["f1_macro"],
        )

    best_name = max(results, key=lambda n: results[n]["f1_macro"])
    best_model = CANDIDATE_MODELS[best_name]
    logger.info("Best model: %s (f1_macro=%.4f)", best_name, results[best_name]["f1_macro"])

    joblib.dump(best_model, config.MODEL_PATH)
    joblib.dump(vectorizer, config.VECTORIZER_PATH)
    joblib.dump(label_encoder, config.LABEL_ENCODER_PATH)

    supports_proba = hasattr(best_model, "predict_proba")

    metadata = {
        "best_model": best_name,
        "supports_proba": supports_proba,
        "class_names": class_names,
        "n_train_rows": len(X_train_text),
        "n_test_rows": len(X_test_text),
        "vectorizer_vocab_size": len(vectorizer.vocabulary_),
        "trained_at_unix": time.time(),
    }
    with config.METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    report = {
        "best_model": best_name,
        "model_comparison": results,
        "metadata": metadata,
        "training_seconds": round(time.time() - t0, 3),
    }
    with config.EVALUATION_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Saved model artifacts to %s", config.MODELS_DIR)
    return report


if __name__ == "__main__":
    run_training()
