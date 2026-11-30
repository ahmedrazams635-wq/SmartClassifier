"""Shared pytest fixtures.

Tests never touch the real data/ or models/ directories: every fixture that
needs a dataset or trained artifacts builds them in a temporary directory and
monkeypatches ml.config's paths to point there, so the real portfolio
artifacts are never overwritten by a test run.
"""

from __future__ import annotations

import random

import pytest

from ml import config

CAT_WORDS = ["cat", "feline", "kitten", "whiskers", "meow", "tabby"]
DOG_WORDS = ["dog", "canine", "puppy", "bark", "fetch", "retriever"]


def _make_sentences(words: list[str], n: int, rng: random.Random) -> list[str]:
    sentences = []
    for i in range(n):
        w1, w2 = rng.sample(words, 2)
        sentences.append(f"The {w1} loves to play with the {w2} every single day number {i}.")
    return sentences


@pytest.fixture()
def tiny_dataset_csv(tmp_path):
    """Write a small, perfectly learnable 2-class CSV dataset and return its path."""
    rng = random.Random(0)
    rows = [(s, "cats") for s in _make_sentences(CAT_WORDS, 20, rng)]
    rows += [(s, "dogs") for s in _make_sentences(DOG_WORDS, 20, rng)]
    rng.shuffle(rows)

    path = tmp_path / "tiny_dataset.csv"
    with path.open("w", encoding="utf-8") as f:
        f.write("text,label\n")
        for text, label in rows:
            f.write(f'"{text}",{label}\n')
    return path


@pytest.fixture()
def isolated_model_dir(tmp_path, monkeypatch):
    """Point every ml.config artifact path at a temp directory."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr(config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(config, "MODEL_PATH", models_dir / "model.joblib")
    monkeypatch.setattr(config, "VECTORIZER_PATH", models_dir / "vectorizer.joblib")
    monkeypatch.setattr(config, "LABEL_ENCODER_PATH", models_dir / "label_encoder.joblib")
    monkeypatch.setattr(config, "METADATA_PATH", models_dir / "metadata.json")
    monkeypatch.setattr(config, "EVALUATION_REPORT_PATH", models_dir / "evaluation_report.json")
    return models_dir


@pytest.fixture()
def trained_artifacts(tiny_dataset_csv, isolated_model_dir, monkeypatch):
    """Train the real pipeline against the tiny dataset in an isolated
    model directory, and return the resulting report dict."""
    monkeypatch.setattr(config, "DATASET_PATH", tiny_dataset_csv)
    from ml.train import run_training

    return run_training()
