# Task 2. Regression on tabular data

Predict the target from 53 anonymized features. The metric is RMSE.

## Solution

EDA is in `eda.ipynb`. The main findings:

- Only feature 6 and feature 7 affect the target, the other features are noise.
- The target depends on feature 6 as a parabola, and the rest is explained by feature 7:
  `target = feature 6² + feature 7`.

So the model is a linear regression on feature 6² and feature 7. RMSE on validation is about 1e-13,
which is just floating point error. Random forest on all raw features gives 0.004 for comparison.

## Setup

```bash
pip install -r requirements.txt
```

Put `train.csv` and `hidden_test.csv` into the `data/` folder.

## Usage

```bash
python train.py
python predict.py
```

`train.py` prints the validation RMSE and saves the model to `model.joblib`.
`predict.py` makes predictions for `data/hidden_test.csv` and saves them to `predictions.csv`.

Paths can be changed with arguments, see `python train.py --help` and `python predict.py --help`.

## Files

- `eda.ipynb` - exploratory data analysis
- `features.py` - feature engineering used by both scripts
- `train.py` - model training
- `predict.py` - inference
- `predictions.csv` - predictions for `hidden_test.csv`
