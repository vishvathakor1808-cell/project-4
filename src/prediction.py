"""Model artifact loading and single/batch review prediction."""

import json
from pathlib import Path
from typing import Dict, Iterable

# pyrefly: ignore[missing-import]
import joblib
import pandas as pd

from config import CANDIDATE_MODELS_PATH, METADATA_PATH, MODEL_PATH


class ModelNotFoundError(FileNotFoundError):
    """Raised when a prediction is requested before training."""


class PredictionInputError(ValueError):
    """Raised when review input is empty or has an invalid type."""


def load_batch_reviews(uploaded_file) -> list:
    """Read uploaded CSV content and validate its review-text column."""
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        frame = pd.read_csv(uploaded_file)
    except (
        OSError,
        UnicodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        raise PredictionInputError(f"Could not read uploaded CSV: {exc}") from exc
    columns = {
        str(column).strip().lower(): column
        for column in frame.columns
    }
    review_column = next(
        (
            columns[candidate]
            for candidate in ("review", "text", "review_text", "content")
            if candidate in columns
        ),
        None,
    )
    if review_column is None:
        raise PredictionInputError(
            "CSV needs a review, text, review_text, or content column."
        )
    return frame[review_column].tolist()


def load_model(model_path: Path = MODEL_PATH):
    """Load a persisted scikit-learn pipeline, giving actionable errors."""
    path = Path(model_path)
    if not path.is_file():
        raise ModelNotFoundError(
            f"Trained model not found at {path}. Add a labeled dataset and run "
            "`python train_model.py` first."
        )
    try:
        return joblib.load(path)
    except (OSError, EOFError, ValueError, AttributeError) as exc:
        raise ModelNotFoundError(f"Could not load trained model at {path}: {exc}") from exc


def load_metadata(metadata_path: Path = METADATA_PATH) -> Dict:
    """Return training metadata, or an empty mapping when metadata is absent."""
    path = Path(metadata_path)
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read model metadata at {path}: {exc}") from exc


def load_candidate_models(candidate_path: Path = CANDIDATE_MODELS_PATH) -> Dict:
    """Load all trained choices when available, falling back to the selected model."""
    path = Path(candidate_path)
    if path.is_file():
        try:
            return joblib.load(path)
        except (OSError, EOFError, ValueError, AttributeError) as exc:
            raise ModelNotFoundError(f"Could not load model choices at {path}: {exc}") from exc
    return {"Selected model": load_model()}


def predict_review(
    review: str,
    model=None,
    model_path: Path = MODEL_PATH,
) -> Dict:
    """Predict sentiment and return the most likely class and probability scores."""
    if not isinstance(review, str):
        raise PredictionInputError("Review must be text.")
    if not review.strip():
        raise PredictionInputError("Enter a movie review before analyzing.")
    if len(review.strip()) < 3:
        raise PredictionInputError("Review is too short; enter at least 3 characters.")
    estimator = model if model is not None else load_model(model_path)
    predicted = str(estimator.predict([review])[0])
    confidence = None
    probabilities = {}
    if hasattr(estimator, "predict_proba"):
        raw_probabilities = estimator.predict_proba([review])[0]
        classes = estimator.classes_
        probabilities = {
            str(label): float(probability)
            for label, probability in zip(classes, raw_probabilities)
        }
        confidence = probabilities.get(predicted)
    return {
        "sentiment": predicted,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def predict_batch(
    reviews: Iterable[str],
    model=None,
    model_path: Path = MODEL_PATH,
) -> pd.DataFrame:
    """Analyze a sequence of reviews and return a results table."""
    values = list(reviews)
    if not values:
        raise PredictionInputError("The uploaded file contains no reviews.")
    if any(not isinstance(review, str) or not review.strip() for review in values):
        raise PredictionInputError("Every row must contain a non-empty review.")
    if any(len(review.strip()) < 3 for review in values):
        raise PredictionInputError("Every review must contain at least 3 characters.")

    estimator = model if model is not None else load_model(model_path)
    predictions = estimator.predict(values)
    probabilities = (
        estimator.predict_proba(values)
        if hasattr(estimator, "predict_proba")
        else None
    )
    records = []
    classes = list(estimator.classes_) if probabilities is not None else []
    for index, (review, label) in enumerate(zip(values, predictions)):
        scores = (
            {str(name): float(value) for name, value in zip(classes, probabilities[index])}
            if probabilities is not None
            else {}
        )
        records.append(
            {
                "review": review,
                "sentiment": str(label),
                "confidence": scores.get(str(label)),
                "probabilities": scores,
            }
        )
    return pd.DataFrame.from_records(records)
