import pytest

from ml.data import load_dataset


def test_load_dataset_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.csv")


def test_load_dataset_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_load_dataset_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("text,label\n")
    with pytest.raises(ValueError, match="empty"):
        load_dataset(path)


def test_load_dataset_rejects_missing_values(tmp_path):
    path = tmp_path / "nan.csv"
    path.write_text("text,label\nhello,cats\n,dogs\n")
    with pytest.raises(ValueError, match="missing text/label"):
        load_dataset(path)


def test_load_dataset_happy_path(tiny_dataset_csv):
    df = load_dataset(tiny_dataset_csv)
    assert set(df.columns) >= {"text", "label"}
    assert len(df) == 40
    assert set(df["label"].unique()) == {"cats", "dogs"}
