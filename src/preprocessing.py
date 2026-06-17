"""Preprocessing utilities for the MNIST neural network pipeline.

This module implements manual normalization of input features and manual
one-hot encoding of target labels.
"""

import numpy as np


def normalize_images(X: np.ndarray) -> np.ndarray:
    """Normalizes pixel values from [0, 255] to [0.0, 1.0].

    Args:
        X: Input image features numpy array of shape (num_samples, 784).

    Returns:
        Normalized float32 numpy array of shape (num_samples, 784).
    """
    return X.astype(np.float32) / 255.0


def one_hot_encode(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Converts a class label vector to a one-hot encoded matrix.

    Args:
        y: Target label vector of shape (num_samples,) containing integer indices.
        num_classes: Total number of classes (default is 10 for MNIST).

    Returns:
        One-hot encoded float32 matrix of shape (num_samples, num_classes).
    """
    m = y.shape[0]
    Y = np.zeros((m, num_classes), dtype=np.float32)
    # Use fancy indexing to set true class positions to 1.0
    Y[np.arange(m), y.astype(int)] = 1.0
    return Y
