"""Forward propagation module for Neural Network layers.

This module defines the Layer class representing a single fully connected layer,
handling weight initialization, forward computation, caching activations, and bias broadcasting.
"""

import numpy as np
from typing import Optional
from src.activation import Activation, Sigmoid, ReLU, Softmax
from src.initialization import Initializer, get_initializer


class Layer:
    """Represents a fully connected (Dense) layer in the Feedforward Neural Network."""

    def __init__(
        self, 
        n_in: int, 
        n_out: int, 
        activation_name: str, 
        initializer_name: str = "he"
    ) -> None:
        """Initializes the layer.

        Args:
            n_in: Number of input features/neurons.
            n_out: Number of neurons in this layer.
            activation_name: Name of the activation function ('relu', 'sigmoid', 'softmax').
            initializer_name: Weight initialization strategy ('random', 'xavier', 'he').
        """
        self.n_in = n_in
        self.n_out = n_out
        
        # Instantiate activation function
        self.activation_name = activation_name.lower()
        if self.activation_name == "relu":
            self.activation: Activation = ReLU()
        elif self.activation_name == "sigmoid":
            self.activation = Sigmoid()
        elif self.activation_name == "softmax":
            self.activation = Softmax()
        else:
            raise ValueError(f"Unknown activation function: {activation_name}")

        # Initialize weights and biases
        initializer = get_initializer(initializer_name)
        self.weights, self.biases = initializer.initialize(n_in, n_out)

        # Cache variables to store during forward pass for backward pass
        self.Z: Optional[np.ndarray] = None      # Pre-activations: Z = A_in * W + b
        self.A_in: Optional[np.ndarray] = None   # Inputs to this layer: A^[l-1]
        self.A_out: Optional[np.ndarray] = None  # Outputs of this layer: A^[l] = g(Z)

        # Cache gradients for optimization updates
        self.dW: Optional[np.ndarray] = None     # Gradient of loss w.r.t weights
        self.db: Optional[np.ndarray] = None     # Gradient of loss w.r.t biases

    def forward(self, A_in: np.ndarray) -> np.ndarray:
        """Performs the forward propagation step for this layer.

        Computes Z = A_in * W + b and A_out = g(Z). Stores input, pre-activation,
        and post-activation in caches for backpropagation.

        Args:
            A_in: Activation input from the previous layer, shape (batch_size, n_in).

        Returns:
            Post-activation matrix, shape (batch_size, n_out).
        """
        self.A_in = A_in
        
        # Compute linear pre-activation (Z = A_in * W + b)
        self.Z = np.dot(A_in, self.weights) + self.biases
        
        # Apply activation function
        self.A_out = self.activation.forward(self.Z)
        
        return self.A_out
