from io import BytesIO

# pyrefly: ignore[missing-import]
import pytest

from src.prediction import (
    PredictionInputError,
    load_batch_reviews,
    predict_batch,
    predict_review,
)


class TinyClassifier:
    classes_ = ["negative", "neutral", "positive"]

    def predict(self, texts):
        labels = []
        for text in texts:
            lowered = text.lower()
            if "excellent" in lowered:
                labels.append("positive")
            elif "boring" in lowered:
                labels.append("negative")
            else:
                labels.append("neutral")
        return labels

    def predict_proba(self, texts):
        return [[0.1, 0.8, 0.1] for _ in texts]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("An excellent movie", "positive"),
        ("A boring movie", "negative"),
        ("An ordinary movie", "neutral"),
    ],
)
def test_predicts_each_sentiment_class(text, expected):
    result = predict_review(text, model=TinyClassifier())
    assert result["sentiment"] == expected
    expected_confidence = 0.8 if expected == "neutral" else 0.1
    assert result["confidence"] == expected_confidence


@pytest.mark.parametrize("text", ["", "  ", "ok"])
def test_rejects_empty_or_too_short_review(text):
    with pytest.raises(PredictionInputError):
        predict_review(text, model=TinyClassifier())


def test_rejects_non_text_input():
    with pytest.raises(PredictionInputError, match="must be text"):
        predict_review(42, model=TinyClassifier())


def test_batch_prediction_returns_rows_and_class_confidence():
    result = predict_batch(["Excellent film", "Boring film"], model=TinyClassifier())
    assert result["sentiment"].tolist() == ["positive", "negative"]
    assert result["confidence"].tolist() == [0.1, 0.1]


def test_batch_rejects_blank_rows():
    with pytest.raises(PredictionInputError, match="non-empty"):
        predict_batch(["good review", ""], model=TinyClassifier())


def test_batch_csv_upload_reads_supported_review_column():
    uploaded = BytesIO(b"review,source\nExcellent acting,critic\nBoring plot,user\n")
    assert load_batch_reviews(uploaded) == ["Excellent acting", "Boring plot"]


def test_batch_csv_upload_requires_review_column():
    uploaded = BytesIO(b"movie,title\nExample,Title\n")
    with pytest.raises(PredictionInputError, match="review.*column"):
        load_batch_reviews(uploaded)
