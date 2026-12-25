from src.history import add_review, add_reviews, clear_history, get_history, get_history_stats


def test_history_persists_batch_and_can_be_cleared(tmp_path):
    database = tmp_path / "history.sqlite3"
    add_review("A lovely movie", "positive", 0.9, db_path=database)
    add_reviews(
        [
            {"review": "A dull movie", "sentiment": "negative", "confidence": 0.8},
            {"review": "An average movie", "sentiment": "neutral", "confidence": 0.7},
        ],
        db_path=database,
    )

    records = get_history(db_path=database)
    stats = get_history_stats(db_path=database)
    assert len(records) == 3
    assert stats == {
        "total": 3,
        "counts": {"negative": 1, "neutral": 1, "positive": 1},
    }

    clear_history(db_path=database)
    assert get_history(db_path=database) == []
