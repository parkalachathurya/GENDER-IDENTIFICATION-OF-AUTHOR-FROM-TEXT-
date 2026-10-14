"""Train and evaluate three classifiers on writing-style features."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from author_gender.features import StyleFeatureTransformer


def build_models(random_state):
    """Create independent pipelines for each classifier."""
    return {
        "logistic_regression": Pipeline([
            ("style_features", StyleFeatureTransformer()),
            ("vectorizer", DictVectorizer()),
            ("scaler", StandardScaler(with_mean=False)),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "svm": Pipeline([
            ("style_features", StyleFeatureTransformer()),
            ("vectorizer", DictVectorizer()),
            ("scaler", StandardScaler(with_mean=False)),
            ("classifier", SVC(class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("style_features", StyleFeatureTransformer()),
            ("vectorizer", DictVectorizer()),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                random_state=random_state,
                class_weight="balanced",
                n_jobs=-1,
            )),
        ]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to the CSV dataset")
    parser.add_argument("--text-column", default="text", help="Column containing text samples")
    parser.add_argument("--label-column", default="gender", help="Column containing class labels")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction, e.g. 0.2")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-dir", default="models", help="Directory for saved models and metrics")
    args = parser.parse_args()

    if not 0.1 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.1 and 0.5")

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    required = [args.text_column, args.label_column]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SystemExit(
            f"Missing column(s): {missing}. Available columns: {list(df.columns)}"
        )

    df = df[required].dropna()
    df[args.text_column] = df[args.text_column].astype(str).str.strip()
    df = df[df[args.text_column] != ""]
    if df[args.label_column].nunique() < 2:
        raise SystemExit("The label column must contain at least two distinct classes.")
    if df[args.label_column].value_counts().min() < 2:
        raise SystemExit(
            "Each class needs at least two rows for a stratified split. "
            "Add more labelled samples or revise the evaluation design."
        )

    X = df[args.text_column]
    y = df[args.label_column].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for name, model in build_models(args.random_state).items():
        print(f"\n{'=' * 65}\nTraining: {name}\n{'=' * 65}")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        labels = sorted(y.unique().tolist())
        report = classification_report(
            y_test, predictions, labels=labels, output_dict=True, zero_division=0
        )
        matrix = confusion_matrix(y_test, predictions, labels=labels)

        print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
        print("\nClassification report:")
        print(classification_report(y_test, predictions, labels=labels, zero_division=0))
        print("Label order for confusion matrix:", labels)
        print(matrix)

        joblib.dump(model, output_dir / f"{name}.joblib")
        results[name] = {
            "accuracy": float(accuracy),
            "labels": labels,
            "confusion_matrix": matrix.tolist(),
            "classification_report": report,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "random_state": args.random_state,
            "test_size": args.test_size,
        }

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved models and metrics to: {output_dir.resolve()}")
    print(f"Metrics file: {metrics_path.resolve()}")
    print("Scores are dataset-dependent. Do not assume they match any previously reported result.")


if __name__ == "__main__":
    main()
