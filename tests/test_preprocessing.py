# pyrefly: ignore[missing-import]
import pytest

from src.preprocessing import clean_text, tokenize_text


def test_clean_text_removes_html_and_normalizes_case():
    assert clean_text("<b>Brilliant</b> MOVIE!!!") == "brilliant movie"


def test_clean_text_rejects_non_string_input():
    with pytest.raises(TypeError, match="must be a string"):
        clean_text(None)


def test_tokenizer_uses_normalized_text():
    assert tokenize_text("A delightful, moving film!") == ["delightful", "moving", "film"]
