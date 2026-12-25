"""Command-line single-review prediction helper."""

import argparse

from src.prediction import ModelNotFoundError, PredictionInputError, predict_review


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict movie review sentiment.")
    parser.add_argument("review", help="Review text to analyze")
    arguments = parser.parse_args()
    try:
        result = predict_review(arguments.review)
    except (ModelNotFoundError, PredictionInputError) as exc:
        parser.error(str(exc))
    print(f"Sentiment: {result['sentiment']}")
    if result["confidence"] is not None:
        print(f"Confidence: {result['confidence']:.1%}")
    if result["probabilities"]:
        print("Class probabilities:")
        for label, score in result["probabilities"].items():
            print(f"  {label}: {score:.1%}")


if __name__ == "__main__":
    main()
