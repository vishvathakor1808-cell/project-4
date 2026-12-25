"""Plotly and word-cloud helpers for the Streamlit dashboard."""

from collections import Counter
from typing import Iterable, Tuple

import pandas as pd
# pyrefly: ignore[missing-import]
import plotly.express as px
# pyrefly: ignore[missing-import]
from wordcloud import WordCloud

from config import SUPPORTED_SENTIMENTS
from src.preprocessing import tokenize_text

COLORS = {"positive": "#18a572", "negative": "#e45757", "neutral": "#e4a83a"}


def sentiment_counts(labels: Iterable[str]) -> pd.DataFrame:
    """Build a stable count table that includes zero-count classes."""
    counts = pd.Series(list(labels), dtype="string").value_counts()
    return pd.DataFrame(
        {
            "sentiment": list(SUPPORTED_SENTIMENTS),
            "reviews": [int(counts.get(label, 0)) for label in SUPPORTED_SENTIMENTS],
        }
    )


def distribution_charts(frame: pd.DataFrame) -> Tuple[object, object]:
    """Create interactive bar and pie charts from sentiment counts."""
    bar = px.bar(
        frame,
        x="sentiment",
        y="reviews",
        color="sentiment",
        color_discrete_map=COLORS,
        text="reviews",
        title="Review distribution",
    )
    bar.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Reviews")
    pie = px.pie(
        frame,
        names="sentiment",
        values="reviews",
        hole=0.55,
        color="sentiment",
        color_discrete_map=COLORS,
        title="Sentiment share",
    )
    return bar, pie


def frequent_words(reviews: Iterable[str], limit: int = 12) -> pd.DataFrame:
    """Count normalized content words for a set of reviews."""
    words = Counter(token for review in reviews for token in tokenize_text(str(review)))
    return pd.DataFrame(words.most_common(limit), columns=["word", "count"])


def make_wordcloud(reviews: Iterable[str]) -> WordCloud:
    """Create a word cloud, refusing empty inputs rather than fabricating content."""
    text = " ".join(str(review) for review in reviews if str(review).strip())
    if not text.strip():
        raise ValueError("There are no reviews in this sentiment class to visualize.")
    return WordCloud(
        width=1000,
        height=450,
        background_color="#101827",
        colormap="viridis",
        collocations=False,
        max_words=100,
    ).generate(text)
