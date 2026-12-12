import numpy as np

def linear_regression_from_scratch(X: list, y: list, lr: float, epochs: int) -> tuple:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.zeros(X.shape[1], dtype=np.float64)
    bias = 0.0
    for _ in range(epochs):
        error = X @ weights + bias - y
        weights -= lr * (2.0 / len(y)) * (X.T @ error)
        bias -= lr * (2.0 / len(y)) * np.sum(error)
    return [round(float(value), 4) for value in weights], round(float(bias), 4)
