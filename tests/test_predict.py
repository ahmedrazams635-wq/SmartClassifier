import pytest

from ml.predict import ModelNotLoadedError, TextClassifier


def test_from_disk_raises_when_artifacts_missing(isolated_model_dir):
    # isolated_model_dir points config at an empty temp directory, so no
    # model/vectorizer/label_encoder files exist yet.
    with pytest.raises(ModelNotLoadedError, match="not found"):
        TextClassifier.from_disk()


def test_predict_returns_known_category(trained_artifacts):
    clf = TextClassifier.from_disk()
    result = clf.predict_one("The kitten loves to play with the tabby every day.")
    assert result.category in {"cats", "dogs"}
    assert result.confidence is None or 0.0 <= result.confidence <= 1.0


def test_predict_batch_preserves_order_and_count(trained_artifacts):
    clf = TextClassifier.from_disk()
    texts = [
        "The puppy loves to play fetch with the retriever every day.",
        "The cat loves to play with the kitten every day.",
    ]
    results = clf.predict(texts)
    assert len(results) == 2
    assert [r.text for r in results] == texts


def test_predict_rejects_empty_list(trained_artifacts):
    clf = TextClassifier.from_disk()
    with pytest.raises(ValueError, match="non-empty list"):
        clf.predict([])


def test_predict_rejects_blank_string(trained_artifacts):
    clf = TextClassifier.from_disk()
    with pytest.raises(ValueError, match="non-empty string"):
        clf.predict(["   "])


def test_predict_rejects_non_string_entry(trained_artifacts):
    clf = TextClassifier.from_disk()
    with pytest.raises(ValueError, match="non-empty string"):
        clf.predict([123])
