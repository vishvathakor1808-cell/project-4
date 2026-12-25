import pandas as pd
# pyrefly: ignore[missing-import]
import pytest

from src.model_training import DatasetError, load_dataset, train_and_save
from src.prediction import ModelNotFoundError, load_model, predict_review


def _sample_reviews():
    patterns = {
        "positive": ("wonderful joyful excellent", "beautiful moving brilliant"),
        "negative": ("awful boring terrible", "dull irritating dreadful"),
        "neutral": ("ordinary average typical", "unremarkable moderate familiar"),
    }
    rows = []
    for label, phrases in patterns.items():
        for index in range(8):
            rows.append(
                {
                    "review": f"{phrases[index % 2]} movie scene character number {index}",
                    "sentiment": label,
                }
            )
    return pd.DataFrame(rows)


def test_missing_dataset_is_reported(tmp_path):
    with pytest.raises(DatasetError, match="Dataset file not found"):
        load_dataset(tmp_path / "missing.csv")


def test_dataset_normalizes_labels_drops_missing_and_duplicates(tmp_path):
    path = tmp_path / "reviews.csv"
    pd.DataFrame(
        [
            {"review": "A good film", "sentiment": "positive"},
            {"review": "A good film", "sentiment": "positive"},
            {"review": "An average film", "sentiment": "neutral"},
            {"review": None, "sentiment": "negative"},
            {"review": "A poor film", "sentiment": "negative"},
        ]
    ).to_csv(path, index=False)
    data = load_dataset(path)
    assert len(data) == 3
    assert set(data["sentiment"]) == {"positive", "negative", "neutral"}


def test_rating_column_maps_five_point_scale(tmp_path):
    path = tmp_path / "ratings.csv"
    pd.DataFrame(
        [
            {"review": "A weak film", "rating": 1},
            {"review": "A poor film", "rating": 2},
            {"review": "An average film", "rating": 3},
            {"review": "A good film", "rating": 4},
            {"review": "An excellent film", "rating": 5},
        ]
    ).to_csv(path, index=False)
    data = load_dataset(path)
    assert data.set_index("review")["sentiment"].to_dict() == {
        "A weak film": "negative",
        "A poor film": "negative",
        "An average film": "neutral",
        "A good film": "positive",
        "An excellent film": "positive",
    }


def test_rating_column_maps_ten_point_scale(tmp_path):
    path = tmp_path / "ratings.csv"
    pd.DataFrame(
        [
            {"review": "A weak film", "rating": 2},
            {"review": "An average film", "rating": 5},
            {"review": "A great film", "rating": 9},
        ]
    ).to_csv(path, index=False)
    data = load_dataset(path)
    assert data.set_index("review")["sentiment"].to_dict() == {
        "A weak film": "negative",
        "An average film": "neutral",
        "A great film": "positive",
    }


def test_missing_model_has_actionable_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="run `python train_model.py`"):
        load_model(tmp_path / "missing.pkl")


def test_training_compares_algorithms_and_persists_pipeline(tmp_path):
    dataset_path = tmp_path / "reviews.csv"
    _sample_reviews().to_csv(dataset_path, index=False)
    model_path = tmp_path / "models" / "sentiment_model.pkl"
    vectorizer_path = tmp_path / "models" / "vectorizer.pkl"
    report, data = train_and_save(dataset_path, model_path, vectorizer_path)

    assert report["class_count"] == 3
    assert set(report["comparison"]) == {
        "Logistic Regression",
        "Naive Bayes",
        "Support Vector Machine",
        "Random Forest",
    }
    assert model_path.is_file()
    assert vectorizer_path.is_file()
    prediction = predict_review(data.iloc[0]["review"], model_path=model_path)
    assert prediction["sentiment"] in {"positive", "negative", "neutral"}
