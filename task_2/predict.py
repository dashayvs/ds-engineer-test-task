"""Predict the target for new data with a model trained by train.py.

Usage:
    python predict.py --data data/hidden_test.csv --model model.joblib --output predictions.csv
"""

import argparse

import joblib
import pandas as pd

from features import make_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Make predictions.")
    parser.add_argument("--data", default="data/hidden_test.csv", help="path to the CSV with features")
    parser.add_argument("--model", default="model.joblib", help="path to the trained model")
    parser.add_argument("--output", default="predictions.csv", help="where to save predictions")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data = pd.read_csv(args.data)
    model = joblib.load(args.model)

    predictions = pd.DataFrame({"target": model.predict(make_features(data))})
    predictions.to_csv(args.output, index=False)
    print(f"{len(predictions)} predictions saved to {args.output}")


if __name__ == "__main__":
    main()
