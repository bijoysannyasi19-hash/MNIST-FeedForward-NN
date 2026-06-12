"""Weight and bias initialization strategies for Neural Networks.

This module implements Random, Xavier (Glorot), and He (Kaiming) 
initialization methods for weights, and zero-initialization for biases.
"""

import numpy as np
from typing import Tuple


class Initializer:
    """Base class for all weight and bias initializers."""
    
    def initialize(self, n_in: int, n_out: int) -> Tuple[np.ndarray, np.ndarray]:
        """Initialize weights and biases for a network layer.

        Args:
            n_in: Number of input units (features) to the layer.
            n_out: Number of output units (neurons) in the layer.

        Returns:
            A tuple of (weights, biases) where:
                - weights has shape (n_in, n_out)
                - biases has shape (1, n_out)
        """
        raise NotImplementedError("Initialize method must be implemented by subclasses.")


class RandomNormalInitializer(Initializer):
    """Initializes weights with small random values from a normal distribution.
    
    W ~ N(0, scale^2)
    b = 0
    """
    def __init__(self, scale: float = 0.01) -> None:
        self.scale = scale

    def initialize(self, n_in: int, n_out: int) -> Tuple[np.ndarray, np.ndarray]:
        weights = np.random.normal(0.0, self.scale, size=(n_in, n_out))
        biases = np.zeros((1, n_out))
        return weights, biases


class XavierInitializer(Initializer):
    """Xavier (Glorot) initialization.
    
    Designed for symmetric activation functions like Sigmoid.
    Supports both normal and uniform variations.
    """
    def __init__(self, uniform: bool = True) -> None:
        self.uniform = uniform

    def initialize(self, n_in: int, n_out: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.uniform:
            # W ~ U(-limit, limit), limit = sqrt(6 / (n_in + n_out))
            limit = np.sqrt(6.0 / (n_in + n_out))
            weights = np.random.uniform(-limit, limit, size=(n_in, n_out))
        else:
            # W ~ N(0, std^2), std = sqrt(2 / (n_in + n_out))
            std = np.sqrt(2.0 / (n_in + n_out))
            weights = np.random.normal(0.0, std, size=(n_in, n_out))
            
        biases = np.zeros((1, n_out))
        return weights, biases


class HeInitializer(Initializer):
    """He (Kaiming) initialization.
    
    Designed for rectifier activation functions like ReLU.
    Supports both normal and uniform variations.
    """
    def __init__(self, uniform: bool = True) -> None:
        self.uniform = uniform

    def initialize(self, n_in: int, n_out: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.uniform:
            # W ~ U(-limit, limit), limit = sqrt(6 / n_in)
            limit = np.sqrt(6.0 / n_in)
            weights = np.random.uniform(-limit, limit, size=(n_in, n_out))
        else:
            # W ~ N(0, std^2), std = sqrt(2 / n_in)
            std = np.sqrt(2.0 / n_in)
            weights = np.random.normal(0.0, std, size=(n_in, n_out))
            
        biases = np.zeros((1, n_out))
        return weights, biases


def get_initializer(method: str) -> Initializer:
    """Helper factory to retrieve the specified initializer by name.

    Args:
        method: The name of the initialization method ('random', 'xavier', 'he').

    Returns:
        An instance of an Initializer class.
    """
    name = method.lower()
    if name == "random":
        return RandomNormalInitializer()
    elif name == "xavier":
        return XavierInitializer(uniform=True)
    elif name == "he":
        return HeInitializer(uniform=True)
    else:
        raise ValueError(f"Unknown initialization method: {method}")
