"""Dataset validation, model comparison, and artifact persistence."""

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

# pyrefly: ignore[missing-import]
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from config import (
    DATASET_PATH,
    LABEL_COLUMN_CANDIDATES,
    MODEL_PATH,
    REVIEW_COLUMN_CANDIDATES,
    VECTORIZER_PATH,
)
from src.evaluation import evaluate_predictions
from src.preprocessing import clean_text, tokenize_text

logger = logging.getLogger(__name__)


class DatasetError(ValueError):
    """Raised when a review dataset is missing or does not meet the schema."""


def _column_name(columns, candidates) -> Optional[str]:
    normalized = {str(column).strip().lower(): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def normalize_label(
    value, *, rating_scale: bool = False, rating_max: Optional[float] = None
) -> Optional[str]:
    """Normalize explicit sentiment labels or map numeric movie ratings by scale."""
    if pd.isna(value):
        return None
    label = str(value).strip().lower()
    if rating_scale:
        try:
            rating = float(label)
        except ValueError:
            rating = None
        if rating is not None:
            if rating_max is not None and rating_max > 5:
                if 1 <= rating <= 10:
                    return "negative" if rating <= 4 else "neutral" if rating <= 6 else "positive"
                return None
            if 1 <= rating <= 5:
                return "negative" if rating <= 2 else "neutral" if rating == 3 else "positive"
            return None
    aliases = {
        "positive": "positive",
        "pos": "positive",
        "1": "positive",
        "negative": "negative",
        "neg": "negative",
        "0": "negative",
        "-1": "negative",
        "neutral": "neutral",
        "neu": "neutral",
    }
    return aliases.get(label)


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Read, validate, normalize, and deduplicate a review CSV."""
    path = Path(path)
    if not path.is_file():
        raise DatasetError(
            "Dataset file not found. Place a CSV at "
            f"{path} with review/text and sentiment/label columns."
        )
    try:
        raw = pd.read_csv(path)
    except (
        OSError,
        UnicodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        raise DatasetError(f"Could not read dataset CSV at {path}: {exc}") from exc

    review_column = _column_name(raw.columns, REVIEW_COLUMN_CANDIDATES)
    label_column = _column_name(raw.columns, LABEL_COLUMN_CANDIDATES)
    if review_column is None or label_column is None:
        raise DatasetError(
            "Dataset must include a review column (review, text, review_text, or content) "
            "and a sentiment column (sentiment, label, rating, or class)."
        )

    data = raw[[review_column, label_column]].rename(
        columns={review_column: "review", label_column: "sentiment"}
    )
    data["review"] = data["review"].where(data["review"].notna(), "").astype(str).str.strip()
    rating_max = (
        pd.to_numeric(data["sentiment"], errors="coerce").max()
        if str(label_column).strip().lower() == "rating"
        else None
    )
    data["sentiment"] = data["sentiment"].map(
        lambda value: normalize_label(
            value,
            rating_scale=str(label_column).strip().lower() == "rating",
            rating_max=rating_max,
        )
    )
    data = data[(data["review"] != "") & data["sentiment"].notna()]
    data = data.drop_duplicates(subset="review", keep="first").reset_index(drop=True)
    if data.empty:
        raise DatasetError("Dataset contains no usable reviews after validation.")
    if data["sentiment"].nunique() < 2:
        raise DatasetError("Training requires at least two distinct sentiment classes.")
    logger.info("Loaded %d usable unique reviews from %s", len(data), path)
    return data


def _build_models() -> Dict[str, object]:
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        tokenizer=tokenize_text,
        token_pattern=None,
        lowercase=False,
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    return {
        "Logistic Regression": Pipeline(
            [
                ("tfidf", vectorizer),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, class_weight="balanced"),
                ),
            ]
        ),
        "Naive Bayes": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        preprocessor=clean_text,
                        tokenizer=tokenize_text,
                        token_pattern=None,
                        lowercase=False,
                        max_features=50000,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                ),
                ("classifier", MultinomialNB()),
            ]
        ),
        "Support Vector Machine": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        preprocessor=clean_text,
                        tokenizer=tokenize_text,
                        token_pattern=None,
                        lowercase=False,
                        max_features=50000,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                ),
                ("classifier", SVC(kernel="linear", probability=True, class_weight="balanced")),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        preprocessor=clean_text,
                        tokenizer=tokenize_text,
                        token_pattern=None,
                        lowercase=False,
                        max_features=30000,
                        ngram_range=(1, 1),
                        sublinear_tf=True,
                    ),
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250, class_weight="balanced", random_state=42, n_jobs=-1
                    ),
                ),
            ]
        ),
    }


def train_and_save(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Compare four classifiers and persist the highest macro-F1 validation model."""
    data = load_dataset(dataset_path)
    labels = sorted(data["sentiment"].unique())
    counts = data["sentiment"].value_counts()
    if counts.min() < 2:
        raise DatasetError(
            "Each sentiment class needs at least two unique reviews for a held-out evaluation."
        )
    test_fraction = max(0.2, len(labels) / len(data))
    x_train, x_test, y_train, y_test = train_test_split(
        data["review"],
        data["sentiment"],
        test_size=test_fraction,
        random_state=42,
        stratify=data["sentiment"],
    )

    metrics_by_model = {}
    trained = {}
    for name, pipeline in _build_models().items():
        pipeline.fit(x_train, y_train)
        scores = evaluate_predictions(y_test, pipeline.predict(x_test), labels)
        metrics_by_model[name] = scores
        trained[name] = pipeline
        logger.info("%s validation macro-F1: %.4f", name, scores["f1_macro"])

    best_name = max(metrics_by_model, key=lambda name: metrics_by_model[name]["f1_macro"])
    # Refit all options on the full dataset after comparing validation scores.
    for pipeline in trained.values():
        pipeline.fit(data["review"], data["sentiment"])
    best_pipeline = trained[best_name]

    model_path, vectorizer_path = Path(model_path), Path(vectorizer_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)
    joblib.dump(best_pipeline.named_steps["tfidf"], vectorizer_path)
    joblib.dump(trained, model_path.parent / "candidate_models.pkl")

    result = {
        "best_model": best_name,
        "labels": labels,
        "metrics": metrics_by_model[best_name],
        "comparison": metrics_by_model,
        "dataset_size": int(len(data)),
        "class_distribution": {
            str(label): int(count) for label, count in data["sentiment"].value_counts().items()
        },
        "class_count": len(labels),
    }
    metadata_path = model_path.parent / "model_metadata.json"
    metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Saved selected %s model to %s", best_name, model_path)
    return result, data
