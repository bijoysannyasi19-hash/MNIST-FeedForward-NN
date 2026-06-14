"""Unit tests for Layer forward propagation.

This module verifies:
  - Weight and bias shapes on layer creation.
  - Hand-crafted linear and activation forward computation.
  - Caching of variables for the backward pass.
"""

import numpy as np
import pytest
from src.forward import Layer


def test_layer_initialization() -> None:
    """Verifies that layer weights and biases have correct shapes and types."""
    n_in, n_out = 784, 256
    layer = Layer(n_in, n_out, activation_name="relu", initializer_name="he")
    
    # Assert weight dimensions (n_in, n_out)
    assert layer.weights.shape == (n_in, n_out)
    # Assert bias dimensions (1, n_out)
    assert layer.biases.shape == (1, n_out)
    # Assert biases are initialized to zero
    assert np.all(layer.biases == 0.0)


def test_layer_forward_computation() -> None:
    """Verifies forward propagation values against manually computed matrix results.

    Uses a hand-calculated test case:
      A_in = [[1.0, 2.0], [-1.0, 0.0]]
      W = [[0.5, -0.5], [1.0, 0.0]]
      b = [[0.1, -0.2]]
      Z_expected = [[2.6, -0.7], [-0.4, 0.3]]
      A_expected = [[2.6, 0.0], [0.0, 0.3]]  (using ReLU)
    """
    layer = Layer(n_in=2, n_out=2, activation_name="relu")
    
    # Override parameters with handcrafted weights & biases
    layer.weights = np.array([[0.5, -0.5], 
                              [1.0, 0.0]])
    layer.biases = np.array([[0.1, -0.2]])
    
    A_in = np.array([[1.0, 2.0], 
                     [-1.0, 0.0]])
    
    # Run forward pass
    A_out = layer.forward(A_in)
    
    # Check pre-activations cache Z
    Z_expected = np.array([[2.6, -0.7], 
                           [-0.4, 0.3]])
    assert np.allclose(layer.Z, Z_expected)
    
    # Check post-activations output A_out
    A_expected = np.array([[2.6, 0.0], 
                           [0.0, 0.3]])
    assert np.allclose(A_out, A_expected)
    assert np.allclose(layer.A_out, A_expected)
    
    # Verify input activations cache
    assert np.allclose(layer.A_in, A_in)
