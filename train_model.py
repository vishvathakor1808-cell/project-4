"""Train, compare, and persist the sentiment classifiers."""

import logging

from src.model_training import DatasetError, train_and_save


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        report, _ = train_and_save()
    except DatasetError as exc:
        raise SystemExit(f"Dataset error: {exc}") from exc
    print(f"Selected model: {report['best_model']}")
    print(f"Observed sentiment classes: {', '.join(report['labels'])}")
    print(f"Unique reviews: {report['dataset_size']}")
    print(f"Validation accuracy: {report['metrics']['accuracy']:.4f}")
    print(f"Validation macro-F1: {report['metrics']['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
