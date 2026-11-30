"""Dataset loading utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"text", "label"}


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the CSV dataset and validate its shape.

    Raises FileNotFoundError if the dataset is missing and ValueError if it
    doesn't have the expected columns or has empty/missing values, so
    problems surface immediately instead of as a cryptic error mid-training.
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)

    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Dataset is empty")

    na_rows = df[["text", "label"]].isna().any(axis=1).sum()
    if na_rows:
        raise ValueError(f"Dataset has {na_rows} row(s) with missing text/label values")

    return df
