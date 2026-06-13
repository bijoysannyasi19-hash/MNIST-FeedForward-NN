"""Unit tests for Categorical Cross-Entropy and Mean Squared Error losses.

This module verifies:
  - Loss values for known forward passes.
  - Loss gradient values for known backward passes.
"""

import numpy as np
import pytest
from src.loss import CategoricalCrossEntropy, MeanSquaredError


def test_cce_loss() -> None:
    """Verifies Categorical Cross Entropy forward pass and analytical derivative."""
    cce = CategoricalCrossEntropy()
    
    # 1. Forward Pass Test
    y_pred = np.array([[0.8, 0.2]])
    y_true = np.array([[1.0, 0.0]])
    
    expected_loss = -np.log(0.8)  # ~0.22314355
    computed_loss = cce.forward(y_pred, y_true)
    assert np.allclose(computed_loss, expected_loss)
    
    # 2. Derivative Test
    # dL/dy_pred = -y_true / (y_pred * m) => for m=1: [-1/0.8, -0/0.2] = [-1.25, 0.0]
    expected_grad = np.array([[-1.25, 0.0]])
    computed_grad = cce.derivative(y_pred, y_true)
    assert np.allclose(computed_grad, expected_grad)


def test_mse_loss() -> None:
    """Verifies Mean Squared Error forward pass and analytical derivative."""
    mse = MeanSquaredError()
    
    # 1. Forward Pass Test
    y_pred = np.array([[0.8, 0.2]])
    y_true = np.array([[1.0, 0.0]])
    
    # Loss: 0.5 * ((0.8-1)^2 + (0.2-0)^2) = 0.5 * (0.04 + 0.04) = 0.04
    expected_loss = 0.04
    computed_loss = mse.forward(y_pred, y_true)
    assert np.allclose(computed_loss, expected_loss)
    
    # 2. Derivative Test
    # dL/dy_pred = (y_pred - y_true) / m => for m=1: [0.8-1.0, 0.2-0.0] = [-0.2, 0.2]
    expected_grad = np.array([[-0.2, 0.2]])
    computed_grad = mse.derivative(y_pred, y_true)
    assert np.allclose(computed_grad, expected_grad)
