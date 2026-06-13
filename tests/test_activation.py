"""Unit tests for activation functions.

This module verifies:
  - Sigmoid forward outputs and derivatives.
  - ReLU forward outputs and derivatives.
  - Softmax forward outputs, boundary cases, and backward Jacobian-vector product.
"""

import numpy as np
import pytest
from src.activation import Sigmoid, ReLU, Softmax


def test_sigmoid_forward() -> None:
    """Verifies Sigmoid forward mapping values and boundary satutation."""
    sigmoid = Sigmoid()
    
    # Sigmoid(0) should be exactly 0.5
    z_zero = np.array([[0.0]])
    assert np.allclose(sigmoid.forward(z_zero), 0.5)
    
    # Test batch boundary saturation
    z_large = np.array([[100.0, -100.0]])
    a_large = sigmoid.forward(z_large)
    assert np.allclose(a_large[0, 0], 1.0, atol=1e-5)
    assert np.allclose(a_large[0, 1], 0.0, atol=1e-5)


def test_sigmoid_derivative() -> None:
    """Verifies analytical Sigmoid derivative: f'(0) = 0.25."""
    sigmoid = Sigmoid()
    z = np.array([[0.0]])
    a = sigmoid.forward(z)
    
    # derivative at 0 is sig(0) * (1 - sig(0)) = 0.5 * 0.5 = 0.25
    assert np.allclose(sigmoid.derivative(z, a), 0.25)


def test_relu_forward() -> None:
    """Verifies ReLU outputs for positive, negative, and zero values."""
    relu = ReLU()
    z = np.array([[-5.0, 0.0, 5.0]])
    expected = np.array([[0.0, 0.0, 5.0]])
    assert np.allclose(relu.forward(z), expected)


def test_relu_derivative() -> None:
    """Verifies ReLU gradient thresholds (1 for z > 0, 0 for z <= 0)."""
    relu = ReLU()
    z = np.array([[-5.0, 0.0, 5.0]])
    a = relu.forward(z)
    expected_grad = np.array([[0.0, 0.0, 1.0]])
    assert np.allclose(relu.derivative(z, a), expected_grad)


def test_softmax_forward() -> None:
    """Verifies Softmax probability constraints and uniform values."""
    softmax = Softmax()
    
    # Equal inputs should yield equal probabilities
    z_equal = np.array([[1.0, 1.0]])
    expected = np.array([[0.5, 0.5]])
    assert np.allclose(softmax.forward(z_equal), expected)
    
    # Test row sum constraints on a larger batch
    z_random = np.random.uniform(-10.0, 10.0, size=(10, 5))
    a_random = softmax.forward(z_random)
    row_sums = np.sum(a_random, axis=1)
    assert np.allclose(row_sums, 1.0)


def test_softmax_backward_step() -> None:
    """Verifies Softmax backward Jacobian-vector product using a manual test case.

    Test case:
      A = [0.7, 0.3]
      dA = [2.0, 1.0]
      Expected dZ = [0.21, -0.21]
    """
    A = np.array([[0.7, 0.3]])
    dA = np.array([[2.0, 1.0]])
    
    dZ = Softmax.backward_step(dA, A)
    expected_dZ = np.array([[0.21, -0.21]])
    
    assert np.allclose(dZ, expected_dZ)
