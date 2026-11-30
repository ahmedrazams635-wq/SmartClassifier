import json

from ml import config


def test_training_produces_artifacts(trained_artifacts):
    assert config.MODEL_PATH.exists()
    assert config.VECTORIZER_PATH.exists()
    assert config.LABEL_ENCODER_PATH.exists()
    assert config.METADATA_PATH.exists()
    assert config.EVALUATION_REPORT_PATH.exists()


def test_training_report_has_metrics_for_every_candidate(trained_artifacts):
    comparison = trained_artifacts["model_comparison"]
    assert set(comparison.keys()) == {"logistic_regression", "linear_svm", "multinomial_naive_bayes"}
    for _name, metrics in comparison.items():
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["f1_macro"] <= 1.0
        assert metrics["labels"] == [0, 1]
        assert len(metrics["confusion_matrix"]) == 2


def test_training_picks_best_model_by_f1(trained_artifacts):
    comparison = trained_artifacts["model_comparison"]
    best_name = trained_artifacts["best_model"]
    best_f1 = comparison[best_name]["f1_macro"]
    assert all(best_f1 >= m["f1_macro"] for m in comparison.values())


def test_training_is_easily_separable_on_tiny_dataset(trained_artifacts):
    # The tiny fixture dataset is designed to be trivially separable, so a
    # well-behaved pipeline should score very highly on it.
    best_metrics = trained_artifacts["model_comparison"][trained_artifacts["best_model"]]
    assert best_metrics["accuracy"] >= 0.75


def test_metadata_file_matches_report(trained_artifacts):
    with config.METADATA_PATH.open() as f:
        metadata = json.load(f)
    assert metadata["best_model"] == trained_artifacts["best_model"]
    assert set(metadata["class_names"]) == {"cats", "dogs"}
