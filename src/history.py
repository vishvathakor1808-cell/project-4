"""Local SQLite persistence for analyzed reviews."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from config import HISTORY_DB_PATH


def _connect(db_path: Path = HISTORY_DB_PATH):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS review_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            confidence REAL,
            created_at TEXT NOT NULL
        )
        """
    )
    return connection


def add_review(
    review: str,
    sentiment: str,
    confidence: Optional[float] = None,
    db_path: Path = HISTORY_DB_PATH,
) -> None:
    """Persist one prediction with a UTC timestamp."""
    with _connect(db_path) as connection:
        connection.execute(
            "INSERT INTO review_history (review, sentiment, confidence, created_at) "
            "VALUES (?, ?, ?, ?)",
            (review, sentiment, confidence, datetime.now(timezone.utc).isoformat()),
        )


def add_reviews(records: Iterable[Dict], db_path: Path = HISTORY_DB_PATH) -> None:
    """Persist multiple prediction records in one transaction."""
    rows = [
        (
            item["review"],
            item["sentiment"],
            item.get("confidence"),
            datetime.now(timezone.utc).isoformat(),
        )
        for item in records
    ]
    if not rows:
        return
    with _connect(db_path) as connection:
        connection.executemany(
            "INSERT INTO review_history (review, sentiment, confidence, created_at) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )


def get_history(limit: int = 1000, db_path: Path = HISTORY_DB_PATH) -> List[Dict]:
    """Return recent review predictions in newest-first order."""
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT id, review, sentiment, confidence, created_at "
            "FROM review_history ORDER BY id DESC LIMIT ?",
            (max(1, int(limit)),),
        ).fetchall()
    return [dict(row) for row in rows]


def get_history_stats(db_path: Path = HISTORY_DB_PATH) -> Dict:
    """Return exact lifetime prediction counts and sentiment distribution."""
    with _connect(db_path) as connection:
        total = connection.execute(
            "SELECT COUNT(*) AS total FROM review_history"
        ).fetchone()["total"]
        rows = connection.execute(
            "SELECT sentiment, COUNT(*) AS count FROM review_history GROUP BY sentiment"
        ).fetchall()
    return {"total": int(total), "counts": {row["sentiment"]: int(row["count"]) for row in rows}}


def clear_history(db_path: Path = HISTORY_DB_PATH) -> None:
    """Remove all stored predictions."""
    with _connect(db_path) as connection:
        connection.execute("DELETE FROM review_history")
