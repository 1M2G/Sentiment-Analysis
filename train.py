"""Train, evaluate, and save the sentiment model from the labelled CSV."""

import argparse

from sentiment_engine import (
    DEFAULT_DATASET_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    train_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS_PATH))
    parser.add_argument("--text-column", default="message")
    parser.add_argument("--label-column", default="sentiment")
    parser.add_argument("--topic-column", default="topic")
    args = parser.parse_args()

    metrics = train_model(
        args.dataset,
        args.model,
        args.metrics,
        text_column=args.text_column,
        label_column=args.label_column,
        topic_column=args.topic_column,
    )
    print(f"Training rows: {metrics['rows_used']}")
    print(f"Trained model: {metrics['model']}")
    print("Holdout model comparison (sorted by macro F1):")
    for score in sorted(
        metrics["models"], key=lambda item: item["f1_macro"], reverse=True
    ):
        print(
            f"  {score['model']}: "
            f"macro F1={score['f1_macro']:.3f}, accuracy={score['accuracy']:.3f}"
        )
    print(
        "Topic supervision: "
        + ("enabled" if metrics["topic_supervision"] else "not available in this dataset")
    )
    print(f"Saved model: {args.model}")
    print(f"Saved evaluation report: {args.metrics}")


if __name__ == "__main__":
    main()
