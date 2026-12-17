import numpy as np

def dropout(X: list, mask: list, drop_prob: float, mode: str) -> list:
    """
    Returns the train-mode dropout result or unchanged test input.
    """
    values = np.asarray(X, dtype=np.float64)
    if mode=="train": values = values * np.asarray(mask, dtype=np.float64)/(1.0-drop_prob)
    return [[round(float(v), 4) for v in row] for row in values]
