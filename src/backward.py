"""Backward propagation module for Neural Network layers.

This module implements the backward pass logic for a layer, computing analytical
gradients for weights (dW), biases (db), and input activations (dA_in) using matrix calculus.
"""

import numpy as np
from src.forward import Layer
from src.activation import Softmax


def layer_backward(layer: Layer, dA_out: np.ndarray) -> np.ndarray:
    """Performs backward propagation through a single Layer.

    Computes the gradients:
      dZ = dA_out * g'(Z) (or Jacobian product if Softmax)
      dW = A_in^T * dZ
      db = sum(dZ, axis=0)
      dA_in = dZ * W^T

    Args:
        layer: The Layer instance containing weights, biases, and caches from the forward pass.
        dA_out: Gradient of the loss with respect to the layer's output activations,
                shape (batch_size, n_out).

    Returns:
        dA_in: Gradient of the loss with respect to the layer's input activations,
               shape (batch_size, n_in).
    """
    if layer.Z is None or layer.A_in is None or layer.A_out is None:
        raise ValueError("Layer caches are empty. Perform forward propagation first.")

    # 1. Compute pre-activation gradient (dZ = dL / dZ)
    if isinstance(layer.activation, Softmax):
        # Softmax requires Jacobian product with incoming dA_out
        dZ = Softmax.backward_step(dA_out, layer.A_out)
    else:
        # Sigmoid / ReLU element-wise derivative
        dZ = dA_out * layer.activation.derivative(layer.Z, layer.A_out)

    # 2. Compute gradients with respect to layer parameters
    # dW = A_in^T * dZ (shape: (n_in, n_out))
    layer.dW = np.dot(layer.A_in.T, dZ)
    
    # db = sum of columns (shape: (1, n_out))
    layer.db = np.sum(dZ, axis=0, keepdims=True)

    # 3. Compute gradient with respect to inputs of this layer (dA_in)
    # dA_in = dZ * W^T (shape: (batch_size, n_in))
    dA_in = np.dot(dZ, layer.weights.T)

    return dA_in
