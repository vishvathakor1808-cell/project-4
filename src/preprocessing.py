"""Consistent text normalization shared by training and inference."""

import re
from html import unescape
from typing import List

# pyrefly: ignore[missing-import]
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")
_HTML_PATTERN = re.compile(r"<[^>]*>")
_STOP_WORDS = ENGLISH_STOP_WORDS.difference({"never", "no", "nor", "not"})
_STEMMER = SnowballStemmer("english")


def clean_text(text: str, *, stem: bool = False) -> str:
    """Strip markup and normalize a review into whitespace-separated tokens."""
    if not isinstance(text, str):
        raise TypeError("Review text must be a string.")

    text = unescape(_HTML_PATTERN.sub(" ", text)).lower()
    tokens = _TOKEN_PATTERN.findall(text)
    tokens = [token for token in tokens if token not in _STOP_WORDS]
    if stem:
        tokens = [_STEMMER.stem(token) for token in tokens]
    return " ".join(tokens)


def tokenize_text(text: str) -> List[str]:
    """Return tokens using the same cleaning rules as model training."""
    return clean_text(text).split()
