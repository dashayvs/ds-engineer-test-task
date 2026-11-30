"""Feature engineering shared by train.py and predict.py."""

import pandas as pd

FEATURES = ["6_sq", "7"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model input: feature 6 squared and feature 7."""
    X = pd.DataFrame(index=df.index)
    X["6_sq"] = df["6"] ** 2
    X["7"] = df["7"]
    return X[FEATURES]
