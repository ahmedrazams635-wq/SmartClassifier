import numpy as np
import pytest

from ml.evaluate import evaluate_predictions

LABELS = ["a", "b", "c"]


def test_perfect_predictions_score_one():
    y = np.array(["a", "b", "c", "a", "b", "c"])
    result = evaluate_predictions(y, y.copy(), LABELS)

    assert result["accuracy"] == 1.0
    assert result["precision_macro"] == 1.0
    assert result["recall_macro"] == 1.0
    assert result["f1_macro"] == 1.0
    assert result["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def test_known_confusion_matrix_and_metrics():
    # Rows = true label, columns = predicted label (order a, b, c).
    y_true = np.array(["a", "a", "a", "b", "b", "c"])
    y_pred = np.array(["a", "a", "b", "b", "c", "c"])
    result = evaluate_predictions(y_true, y_pred, LABELS)

    assert result["confusion_matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert result["accuracy"] == pytest.approx(4 / 6)
    # precision: a=2/2, b=1/2, c=1/2 -> mean 2/3
    assert result["precision_macro"] == pytest.approx(2 / 3)
    # recall: a=2/3, b=1/2, c=1/1 -> mean 13/18
    assert result["recall_macro"] == pytest.approx(13 / 18)
    # f1: a=0.8, b=0.5, c=2/3 -> mean
    assert result["f1_macro"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)


def test_labels_are_returned_and_order_the_matrix():
    y_true = np.array(["a", "b"])
    y_pred = np.array(["b", "b"])
    result = evaluate_predictions(y_true, y_pred, ["b", "a", "c"])

    assert result["labels"] == ["b", "a", "c"]
    # Row/column order follows the labels argument: b, a, c.
    assert result["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [0, 0, 0]]


def test_label_never_predicted_or_present_does_not_raise_or_nan():
    y_true = np.array(["a", "a", "b", "b"])
    y_pred = np.array(["a", "a", "b", "b"])
    result = evaluate_predictions(y_true, y_pred, LABELS)

    # "c" has no samples and no predictions. Macro metrics are averaged over
    # the classes that actually occur, so they stay finite and equal 1.0 here,
    # while the confusion matrix still has an all-zero row/column for "c".
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        assert np.isfinite(result[key])
        assert result[key] == 1.0
    assert result["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 0]]


def test_result_is_json_serialisable():
    import json

    y_true = np.array(["a", "b", "c"])
    y_pred = np.array(["a", "c", "c"])
    result = evaluate_predictions(y_true, y_pred, LABELS)

    json.dumps(result)  # plain floats/lists only, no numpy types
    assert isinstance(result["accuracy"], float)
    assert isinstance(result["confusion_matrix"][0][0], int)
