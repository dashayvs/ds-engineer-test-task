from abc import ABC, abstractmethod

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn


class DigitClassificationInterface(ABC):
    """Interface for digit classification models.

    `preprocess` converts a 28x28x1 image into the model's input format,
    `predict` returns a digit for that input.
    """

    @abstractmethod
    def preprocess(self, image: np.ndarray):
        """Convert a 28x28x1 image into the model input."""

    @abstractmethod
    def predict(self, x) -> int:
        """Predict a digit from the model input."""

    def train(self, *args, **kwargs) -> None:
        raise NotImplementedError(f"{type(self).__name__}.train is not implemented")


class CNNModel(DigitClassificationInterface):
    """Convolutional neural network. Input: tensor 28x28x1. Weights are not trained."""

    def __init__(self):
        self.model = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(8 * 13 * 13, 10),
        ).eval()

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        return torch.tensor(image, dtype=torch.float32)

    def predict(self, x: torch.Tensor) -> int:
        with torch.no_grad():
            return int(self.model(x.permute(2, 0, 1).unsqueeze(0)).argmax())


class RandomForestModel(DigitClassificationInterface):
    """Random forest. Input: 1-d array of length 784.

    Fitted on random data only so that predict can be called.
    """

    def __init__(self):
        rng = np.random.default_rng(42)
        self.model = RandomForestClassifier(n_estimators=10, random_state=42)
        self.model.fit(rng.random((10, 784)), np.arange(10))

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        return image.reshape(784)

    def predict(self, x: np.ndarray) -> int:
        return int(self.model.predict(x.reshape(1, -1))[0])


class RandomModel(DigitClassificationInterface):
    """Returns a random digit. Input: 10x10 center crop of the image."""

    def __init__(self):
        self.rng = np.random.default_rng()

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        return image[9:19, 9:19, 0]

    def predict(self, x: np.ndarray) -> int:
        return int(self.rng.integers(10))


class DigitClassifier:
    """Predicts a digit from a 28x28x1 image with the chosen algorithm.

    Args:
        algorithm: one of the registered algorithms ("cnn", "rf", "rand").
    """

    IMAGE_SHAPE = (28, 28, 1)
    MODELS: dict[str, type[DigitClassificationInterface]] = {
        "cnn": CNNModel,
        "rf": RandomForestModel,
        "rand": RandomModel,
    }

    def __init__(self, algorithm: str):
        if algorithm not in self.MODELS:
            raise ValueError(f"Unknown algorithm '{algorithm}', expected one of {list(self.MODELS)}")
        self.model = self.MODELS[algorithm]()

    def predict(self, image: np.ndarray) -> int:
        image = np.asarray(image)
        if image.shape != self.IMAGE_SHAPE:
            raise ValueError(f"Expected image of shape {self.IMAGE_SHAPE}, got {image.shape}")
        return self.model.predict(self.model.preprocess(image))

    def train(self, *args, **kwargs) -> None:
        self.model.train(*args, **kwargs)
