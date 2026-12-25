"""Project paths and shared sentiment configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DATASET_PATH = DATASET_DIR / "movie_reviews.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "sentiment_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
CANDIDATE_MODELS_PATH = MODELS_DIR / "candidate_models.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
HISTORY_DB_PATH = PROJECT_ROOT / "data" / "review_history.sqlite3"

REVIEW_COLUMN_CANDIDATES = ("review", "text", "review_text", "content")
LABEL_COLUMN_CANDIDATES = ("sentiment", "label", "rating", "class")
SUPPORTED_SENTIMENTS = ("negative", "neutral", "positive")
MIN_REVIEW_LENGTH = 3
