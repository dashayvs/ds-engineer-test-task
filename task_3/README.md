# Task 3. MNIST classifier

A digit classifier that works with three algorithms: `cnn`, `rf` and `rand`.
Whatever algorithm is chosen, it takes a 28x28x1 image and returns a single integer.

## Solution

All code is in `digit_classifier.py`:

- `DigitClassificationInterface` - interface for models with two methods:
  `preprocess` converts a 28x28x1 image into the model's input format, `predict` returns a digit.
- `CNNModel` (input: tensor 28x28x1), `RandomForestModel` (input: array of length 784)
  and `RandomModel` (input: 10x10 center crop) implement this interface.
- `DigitClassifier` chooses the model by name, checks the input shape and returns the prediction.

Models are not trained, and `train` raises `NotImplementedError`, as required by the task.

To add a new model, create a class that implements `DigitClassificationInterface`
and add it to `DigitClassifier.MODELS`.

## Usage

```bash
pip install -r requirements.txt
```

```python
from digit_classifier import DigitClassifier

DigitClassifier("cnn").predict(image)  # image: numpy array of shape (28, 28, 1)
```

Examples are in `demo.ipynb`.
