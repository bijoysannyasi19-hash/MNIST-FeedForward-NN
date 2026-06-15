"""Unit tests for backward propagation.

This module verifies:
  - Analytical layer backpropagation outputs (dW, db, dA_in) on handcrafted matrices.
  - Finite-difference numerical gradient checking on a toy multi-layer network.
"""

import numpy as np
import pytest
from src.config import NetworkConfig
from src.forward import Layer
from src.backward import layer_backward
from src.model import NeuralNetwork
from src.preprocessing import one_hot_encode


def test_analytical_layer_backward() -> None:
    """Verifies analytical gradients of a single layer against handcrafted matrices.

    Reuses forward outputs:
      A_in = [[1.0, 2.0], [-1.0, 0.0]]
      W = [[0.5, -0.5], [1.0, 0.0]]
      b = [[0.1, -0.2]]
      Z = [[2.6, -0.7], [-0.4, 0.3]]
      A_out = [[2.6, 0.0], [0.0, 0.3]]

    Given incoming dA_out:
      dA_out = [[1.0, -1.0], [2.0, 3.0]]

    Asserts:
      dZ = [[1.0, 0.0], [0.0, 3.0]]
      dW = [[1.0, -3.0], [2.0, 0.0]]
      db = [[1.0, 3.0]]
      dA_in = [[0.5, 1.0], [-1.5, 0.0]]
    """
    layer = Layer(n_in=2, n_out=2, activation_name="relu")
    
    # Manually configure parameter and caches
    layer.weights = np.array([[0.5, -0.5], 
                              [1.0, 0.0]])
    layer.biases = np.array([[0.1, -0.2]])
    
    layer.A_in = np.array([[1.0, 2.0], 
                           [-1.0, 0.0]])
    layer.Z = np.array([[2.6, -0.7], 
                        [-0.4, 0.3]])
    layer.A_out = np.array([[2.6, 0.0], 
                            [0.0, 0.3]])
    
    dA_out = np.array([[1.0, -1.0], 
                       [2.0, 3.0]])
    
    # Run backprop
    dA_in = layer_backward(layer, dA_out)
    
    # Expected results
    expected_dW = np.array([[1.0, -3.0], 
                            [2.0, 0.0]])
    expected_db = np.array([[1.0, 3.0]])
    expected_dA_in = np.array([[0.5, 1.0], 
                               [-1.5, 0.0]])
    
    assert np.allclose(layer.dW, expected_dW)
    assert np.allclose(layer.db, expected_db)
    assert np.allclose(dA_in, expected_dA_in)


def test_numerical_gradient_checking() -> None:
    """Verifies backpropagation accuracy using Numerical Gradient Checking.

    Computes analytical gradients via model.backward and compares them with
    numerical gradients computed via finite differences.
    """
    # 1. Setup a toy network config
    config = NetworkConfig(
        input_dim=4,
        hidden_layers=[5, 3],
        output_dim=2,
        activations=["sigmoid", "sigmoid", "softmax"],
        loss_function="cce",
        seed=42
    )
    
    model = NeuralNetwork(config)
    
    # Create small input batch and target labels
    np.random.seed(42)
    X = np.random.normal(size=(3, 4))
    y = np.array([0, 1, 0])
    Y_oh = one_hot_encode(y, num_classes=2)
    
    # 2. Run analytical forward and backward passes
    y_pred = model.forward(X)
    model.backward(y_pred, Y_oh)
    
    # 3. Perform numerical gradient check for all layers
    epsilon = 1e-5
    tolerance = 1e-5
    
    for idx, layer in enumerate(model.layers):
        # --- Check Weight Gradients ---
        analytical_dW = layer.dW
        numerical_dW = np.zeros_like(layer.weights)
        
        # Iterate over every cell in the weight matrix
        for i in range(layer.weights.shape[0]):
            for j in range(layer.weights.shape[1]):
                original_w = layer.weights[i, j]
                
                # Perturb weight positively: w + eps
                layer.weights[i, j] = original_w + epsilon
                y_pred_pos = model.forward(X)
                loss_pos = model.compute_loss(y_pred_pos, Y_oh)
                
                # Perturb weight negatively: w - eps
                layer.weights[i, j] = original_w - epsilon
                y_pred_neg = model.forward(X)
                loss_neg = model.compute_loss(y_pred_neg, Y_oh)
                
                # Restore original weight
                layer.weights[i, j] = original_w
                
                # Compute finite-difference numerical gradient
                numerical_dW[i, j] = (loss_pos - loss_neg) / (2.0 * epsilon)
                
        # Compute relative difference: ||dW_a - dW_n|| / (||dW_a|| + ||dW_n||)
        diff_w = np.linalg.norm(analytical_dW - numerical_dW) / (
            np.linalg.norm(analytical_dW) + np.linalg.norm(numerical_dW) + 1e-15
        )
        assert diff_w < tolerance, f"Layer {idx} weights gradient check failed. Rel diff: {diff_w}"
        
        # --- Check Bias Gradients ---
        analytical_db = layer.db
        numerical_db = np.zeros_like(layer.biases)
        
        # Iterate over bias vector
        for j in range(layer.biases.shape[1]):
            original_b = layer.biases[0, j]
            
            # Perturb bias positively: b + eps
            layer.biases[0, j] = original_b + epsilon
            y_pred_pos = model.forward(X)
            loss_pos = model.compute_loss(y_pred_pos, Y_oh)
            
            # Perturb bias negatively: b - eps
            layer.biases[0, j] = original_b - epsilon
            y_pred_neg = model.forward(X)
            loss_neg = model.compute_loss(y_pred_neg, Y_oh)
            
            # Restore original bias
            layer.biases[0, j] = original_b
            
            # Compute numerical gradient
            numerical_db[0, j] = (loss_pos - loss_neg) / (2.0 * epsilon)
            
        diff_b = np.linalg.norm(analytical_db - numerical_db) / (
            np.linalg.norm(analytical_db) + np.linalg.norm(numerical_db) + 1e-15
        )
        assert diff_b < tolerance, f"Layer {idx} biases gradient check failed. Rel diff: {diff_b}"
        
    print("Numerical gradient checking successfully passed for all layers!")
