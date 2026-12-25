"""Streamlit dashboard for movie-review sentiment analysis."""

import json
import logging

# pyrefly: ignore[missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore[missing-import]
import plotly.express as px
import seaborn as sns
# pyrefly: ignore[missing-import]
import streamlit as st

from config import DATASET_PATH, SUPPORTED_SENTIMENTS
from src.history import (
    add_review,
    add_reviews,
    clear_history,
    get_history,
    get_history_stats,
)
from src.model_training import DatasetError, load_dataset, train_and_save
from src.prediction import (
    ModelNotFoundError,
    PredictionInputError,
    load_candidate_models,
    load_batch_reviews,
    load_metadata,
    predict_batch,
    predict_review,
)
from src.visualization import (
    COLORS,
    distribution_charts,
    frequent_words,
    make_wordcloud,
    sentiment_counts,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="CineSense | Review Intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def cached_candidates():
    return load_candidate_models()


@st.cache_data
def cached_dataset(path: str):
    return load_dataset(path)


def _render_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def _render_overview() -> None:
    _render_header("Movie Review Intelligence", "A practical, locally run NLP sentiment workbench.")
    st.markdown(
        "Explore review sentiment, compare machine-learning models, and analyze individual "
        "or uploaded reviews. Predictions are produced by a model trained on your labeled data."
    )
    try:
        stats = get_history_stats()
    except Exception as exc:
        logger.exception("Could not read review history")
        st.error(f"Review history is unavailable: {exc}")
        stats = {"total": 0, "counts": {}}
    counts = {
        name: stats["counts"].get(name, 0) for name in SUPPORTED_SENTIMENTS
    }
    metrics = st.columns(4)
    metrics[0].metric("Reviews analyzed", stats["total"])
    metrics[1].metric("Positive", counts["positive"])
    metrics[2].metric("Negative", counts["negative"])
    metrics[3].metric("Neutral", counts["neutral"])
    if stats["total"]:
        history_distribution = pd.DataFrame(
            {
                "sentiment": list(SUPPORTED_SENTIMENTS),
                "reviews": [counts[name] for name in SUPPORTED_SENTIMENTS],
            }
        )
        chart, pie = distribution_charts(history_distribution)
        left, right = st.columns(2)
        left.plotly_chart(chart, use_container_width=True)
        right.plotly_chart(pie, use_container_width=True)
    else:
        st.info("Your analysis summary will appear here after the first prediction.")
    try:
        metadata = load_metadata()
        if metadata:
            st.caption(
                f"Active selected model: **{metadata['best_model']}** · "
                f"trained on {metadata['dataset_size']:,} unique labeled reviews · "
                f"{metadata['class_count']} class(es)"
            )
    except ValueError as exc:
        st.warning(str(exc))


def _render_analyzer(model, model_name: str) -> None:
    _render_header("Sentiment Analyzer", "Analyze a movie review with the selected model.")
    review = st.text_area(
        "Movie review",
        key="single_review",
        height=220,
        placeholder="Write or paste a review here…",
        help="Enter at least 3 characters. Your review is stored in local review history only when you click Analyze.",
    )
    live_preview = st.checkbox("Preview sentiment while typing", value=False)
    submitted = st.button("Analyze review", type="primary", use_container_width=False)
    if submitted and not review.strip():
        st.error("Enter a movie review before analyzing.")
        return
    if review.strip() and (submitted or live_preview):
        try:
            result = predict_review(review, model=model)
        except PredictionInputError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            logger.exception("Review prediction failed")
            st.error(f"Prediction failed: {exc}")
            return
        sentiment = result["sentiment"]
        icon = {"positive": "😊", "negative": "☹️", "neutral": "😐"}.get(sentiment, "🎬")
        message = f"{icon} **{sentiment.title()} sentiment** · Model: {model_name}"
        if sentiment == "positive":
            st.success(message)
        elif sentiment == "negative":
            st.error(message)
        else:
            st.info(message)
        confidence = result["confidence"]
        if confidence is not None:
            st.metric("Prediction confidence", f"{confidence:.1%}")
            st.progress(min(max(float(confidence), 0.0), 1.0))
        if result["probabilities"]:
            probability_frame = pd.DataFrame(
                {
                    "Sentiment": list(result["probabilities"]),
                    "Probability": list(result["probabilities"].values()),
                }
            )
            st.bar_chart(probability_frame.set_index("Sentiment"))
        if submitted:
            try:
                add_review(review.strip(), sentiment, confidence)
                st.success("Prediction saved to local review history.")
            except Exception as exc:
                logger.exception("Could not save prediction to history")
                st.error(f"Prediction succeeded, but saving history failed: {exc}")


def _render_batch(model) -> None:
    _render_header("Batch Analysis", "Upload a CSV with a review, text, review_text, or content column.")
    uploaded = st.file_uploader("Choose a review CSV", type=["csv"])
    if uploaded is None:
        st.info("Each row must contain one non-empty review. Results can be downloaded as CSV.")
        return
    if st.button("Analyze uploaded reviews", type="primary"):
        try:
            reviews = load_batch_reviews(uploaded)
            result = predict_batch(reviews, model=model)
        except PredictionInputError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            logger.exception("Batch prediction failed")
            st.error(f"Batch analysis failed: {exc}")
            return
        st.session_state["batch_result"] = result
        try:
            add_reviews(result.to_dict(orient="records"))
        except Exception as exc:
            logger.exception("Could not save batch history")
            st.warning(f"Predictions completed, but history could not be saved: {exc}")
    result = st.session_state.get("batch_result")
    if result is not None:
        display = result.copy()
        display["confidence"] = display["confidence"].map(
            lambda value: f"{value:.1%}" if pd.notna(value) else "N/A"
        )
        st.dataframe(display.drop(columns=["probabilities"]), use_container_width=True)
        csv_result = result.copy()
        csv_result["probabilities"] = csv_result["probabilities"].map(
            lambda value: json.dumps(value, ensure_ascii=False)
        )
        st.download_button(
            "Download prediction report",
            data=csv_result.to_csv(index=False).encode("utf-8"),
            file_name="movie_review_predictions.csv",
            mime="text/csv",
        )
        st.caption(f"{len(result):,} reviews analyzed.")


def _render_analytics() -> None:
    _render_header("Data Analytics", "Explore sentiment labels in the supplied, cleaned dataset.")
    try:
        data = cached_dataset(str(DATASET_PATH))
    except DatasetError as exc:
        st.warning(str(exc))
        st.info("Add a genuine labeled CSV dataset to the dataset folder, then refresh this page.")
        return
    counts = sentiment_counts(data["sentiment"])
    total = len(data)
    st.metric("Usable unique reviews", f"{total:,}")
    st.caption(
        f"Observed labels: {', '.join(sorted(data['sentiment'].unique()))}. "
        "No missing sentiment class is inferred or filled."
    )
    distribution = counts.copy()
    distribution["percentage"] = distribution["reviews"].map(
        lambda value: value / total * 100 if total else 0
    )
    left, right = st.columns(2)
    bar, pie = distribution_charts(counts)
    left.plotly_chart(bar, use_container_width=True)
    right.plotly_chart(pie, use_container_width=True)
    st.dataframe(distribution, use_container_width=True, hide_index=True)

    for sentiment in ("positive", "negative"):
        st.subheader(f"{sentiment.title()} review language")
        class_reviews = data.loc[data["sentiment"] == sentiment, "review"]
        if class_reviews.empty:
            st.info(f"No {sentiment} reviews are present in this dataset.")
            continue
        left, right = st.columns([1, 1.3])
        left.dataframe(frequent_words(class_reviews), use_container_width=True, hide_index=True)
        try:
            cloud = make_wordcloud(class_reviews)
            figure, axis = plt.subplots(figsize=(9, 4))
            axis.imshow(cloud, interpolation="bilinear")
            axis.axis("off")
            right.pyplot(figure, use_container_width=True)
            plt.close(figure)
        except ValueError as exc:
            right.info(str(exc))


def _render_performance() -> None:
    _render_header("Model Performance", "Held-out validation metrics from the most recent training run.")
    try:
        metadata = load_metadata()
    except ValueError as exc:
        st.error(str(exc))
        return
    if not metadata:
        st.info("No training report is available. Add a labeled dataset and train the models.")
        return
    metrics = metadata["metrics"]
    st.caption(
        f"Selected: {metadata['best_model']} · {metadata['dataset_size']:,} unique reviews · "
        f"{metadata['class_count']} observed classes"
    )
    cards = st.columns(4)
    cards[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    cards[1].metric("Macro precision", f"{metrics['precision_macro']:.1%}")
    cards[2].metric("Macro recall", f"{metrics['recall_macro']:.1%}")
    cards[3].metric("Macro F1", f"{metrics['f1_macro']:.1%}")
    names = list(metadata["comparison"])
    comparison = pd.DataFrame(
        [
            {
                "Algorithm": name,
                "Accuracy": metadata["comparison"][name]["accuracy"],
                "Macro F1": metadata["comparison"][name]["f1_macro"],
            }
            for name in names
        ]
    )
    st.plotly_chart(
        px.bar(
            comparison.melt(id_vars="Algorithm", var_name="Metric", value_name="Score"),
            x="Algorithm",
            y="Score",
            color="Metric",
            barmode="group",
            title="Validation comparison",
            range_y=[0, 1],
        ),
        use_container_width=True,
    )
    class_names = metadata["labels"]
    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    matrix_frame = pd.DataFrame(
        matrix,
        index=[f"Actual {name}" for name in class_names],
        columns=[f"Predicted {name}" for name in class_names],
    )
    left, right = st.columns([1, 1.4])
    left.subheader("Confusion matrix")
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        matrix_frame,
        annot=True,
        fmt="d",
        cmap="Purples",
        cbar=False,
        ax=axis,
    )
    left.pyplot(figure, use_container_width=True)
    plt.close(figure)
    right.subheader("Classification report")
    report = metrics["classification_report"]
    class_report = pd.DataFrame(
        {label: report[label] for label in class_names if label in report}
    ).T
    right.dataframe(class_report, use_container_width=True)
    st.caption(
        "Metrics are calculated on the held-out split. Class labels are exactly those present "
        "in the dataset; binary datasets do not produce three-class claims."
    )


def _render_history() -> None:
    _render_header("Review History", "Recent predictions saved locally in a SQLite database.")
    try:
        history = get_history()
    except Exception as exc:
        logger.exception("Could not load review history")
        st.error(f"Could not load review history: {exc}")
        return
    if not history:
        st.info("No analyzed reviews yet.")
        return
    frame = pd.DataFrame(history)
    frame["confidence"] = frame["confidence"].map(
        lambda value: f"{value:.1%}" if pd.notna(value) else "N/A"
    )
    frame = frame.rename(
        columns={
            "created_at": "Prediction time (UTC)",
            "sentiment": "Sentiment",
            "confidence": "Confidence",
            "review": "Review",
        }
    )
    st.dataframe(
        frame[["Prediction time (UTC)", "Review", "Sentiment", "Confidence"]],
        use_container_width=True,
        hide_index=True,
    )
    if st.button("Clear review history", type="secondary"):
        try:
            clear_history()
            st.success("Review history cleared.")
            st.rerun()
        except Exception as exc:
            logger.exception("Could not clear review history")
            st.error(f"Could not clear history: {exc}")


def main() -> None:
    st.sidebar.title("🎬 CineSense")
    st.sidebar.caption("Movie Review Intelligence")
    page = st.sidebar.radio(
        "Navigate",
        [
            "Overview",
            "Sentiment Analyzer",
            "Batch Analysis",
            "Data Analytics",
            "Model Performance",
            "Review History",
        ],
    )
    try:
        candidates = cached_candidates()
    except ModelNotFoundError as exc:
        candidates = {}
        st.sidebar.warning("No trained model")
        st.sidebar.caption(str(exc))
    except Exception as exc:
        candidates = {}
        logger.exception("Could not load model artifacts")
        st.sidebar.error(f"Model loading failed: {exc}")

    model = None
    model_name = ""
    if candidates:
        options = list(candidates)
        default = st.session_state.get("selected_model", options[0])
        if default not in options:
            default = options[0]
        model_name = st.sidebar.selectbox(
            "Prediction model", options, index=options.index(default)
        )
        st.session_state["selected_model"] = model_name
        model = candidates[model_name]
    else:
        st.sidebar.info("Train a model to enable prediction.")

    with st.sidebar.expander("Model training", expanded=False):
        st.caption(f"Expected CSV: `{DATASET_PATH}`")
        if st.button("Retrain and compare models", disabled=False):
            try:
                with st.spinner("Training four classifiers and comparing validation scores…"):
                    report, _ = train_and_save()
                cached_candidates.clear()
                cached_dataset.clear()
                st.success(f"Selected {report['best_model']} by validation macro-F1.")
                st.rerun()
            except (DatasetError, ValueError, OSError) as exc:
                st.error(str(exc))
            except Exception as exc:
                logger.exception("Model training failed")
                st.error(f"Training failed: {exc}")

    if page == "Overview":
        _render_overview()
    elif page == "Sentiment Analyzer":
        if model is None:
            st.warning("Train a model before making predictions.")
        else:
            _render_analyzer(model, model_name)
    elif page == "Batch Analysis":
        if model is None:
            st.warning("Train a model before analyzing uploaded reviews.")
        else:
            _render_batch(model)
    elif page == "Data Analytics":
        _render_analytics()
    elif page == "Model Performance":
        _render_performance()
    else:
        _render_history()


if __name__ == "__main__":
    main()
