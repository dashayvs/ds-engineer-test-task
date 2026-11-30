"""Train a linear regression on feature 6² and feature 7 and save it to a file.

Usage:
    python train.py --data data/train.csv --model model.joblib
"""

import argparse

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from features import make_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the model.")
    parser.add_argument("--data", default="data/train.csv", help="path to the training CSV")
    parser.add_argument("--model", default="model.joblib", help="where to save the trained model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train = pd.read_csv(args.data)
    X, y = make_features(train), train["target"]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    rmse = root_mean_squared_error(y_val, model.predict(X_val))
    print(f"validation RMSE: {rmse:.3g}")

    model = LinearRegression().fit(X, y)
    joblib.dump(model, args.model)
    print(f"model saved to {args.model}")


if __name__ == "__main__":
    main()
