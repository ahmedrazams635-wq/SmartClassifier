import pytest

from ml.preprocessing import build_vectorizer, clean_batch, clean_text


def test_clean_text_lowercases_and_strips_punctuation():
    assert clean_text("Hello, WORLD!!") == "hello world"


def test_clean_text_removes_urls():
    cleaned = clean_text("Check this out https://example.com/page now")
    assert "http" not in cleaned
    assert "example" not in cleaned
    assert cleaned == "check this out now"


def test_clean_text_collapses_whitespace():
    assert clean_text("too    many     spaces\n\there") == "too many spaces here"


def test_clean_text_rejects_non_string():
    with pytest.raises(TypeError):
        clean_text(12345)


def test_clean_batch_preserves_order_and_length():
    inputs = ["Hello World", "Second Item", "Third!"]
    cleaned = clean_batch(inputs)
    assert len(cleaned) == len(inputs)
    assert cleaned[0] == "hello world"
    assert cleaned[2] == "third"


def test_build_vectorizer_has_expected_settings():
    vec = build_vectorizer(max_features=123)
    assert vec.max_features == 123
    assert vec.ngram_range == (1, 2)
    assert vec.stop_words == "english"
