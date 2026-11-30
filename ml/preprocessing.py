"""Text cleaning and feature-extraction utilities.

Keeping preprocessing in one place means the exact same transformation is
applied at training time and at prediction time, which is what makes the
saved pipeline reproducible.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer

_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z0-9\s]")


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation and collapse whitespace.

    Raises TypeError for non-string input so callers get an explicit,
    early failure instead of a confusing downstream error.
    """
    if not isinstance(text, str):
        raise TypeError(f"clean_text expected a string, got {type(text).__name__}")

    cleaned = text.lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def clean_batch(texts: list[str]) -> list[str]:
    """Apply clean_text to a list of texts, preserving order."""
    return [clean_text(t) for t in texts]


def build_vectorizer(max_features: int = 5000) -> TfidfVectorizer:
    """Construct the TF-IDF vectorizer used throughout the pipeline.

    A dedicated preprocessor/tokenizer isn't needed because clean_text is
    applied to the corpus before it reaches the vectorizer; the vectorizer
    itself just needs sensible n-gram and stop-word settings.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
    )
