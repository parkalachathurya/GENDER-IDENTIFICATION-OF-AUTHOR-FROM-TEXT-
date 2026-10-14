"""Predict a dataset label from one text sample using a saved model."""
import argparse
from pathlib import Path

import joblib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a saved .joblib model")
    parser.add_argument("--text", required=True, help="Text sample to classify")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(
            f"Model not found: {model_path}. Run train.py first to create a model."
        )

    model = joblib.load(model_path)
    prediction = model.predict([args.text])[0]
    print(f"Predicted dataset label: {prediction}")
    print("Note: this is a statistical prediction, not a definitive statement about a person.")


if __name__ == "__main__":
    main()
