"""Neural Network model class orchestrating layers, forward, and backward passes.

This module implements the NeuralNetwork class, which compiles the network layers,
initializes activations, performs training/evaluation steps, and supports saving/loading.
"""

import numpy as np
from typing import List, Tuple, Optional
from src.config import NetworkConfig
from src.forward import Layer
from src.backward import layer_backward
from src.loss import Loss, get_loss
from src.optimizer import Optimizer, get_optimizer
from src.utils import set_seed


class NeuralNetwork:
    """A Feedforward Neural Network built from scratch using NumPy."""

    def __init__(self, config: NetworkConfig) -> None:
        """Initializes the NeuralNetwork from configuration.

        Args:
            config: NetworkConfig instance specifying hyperparameters and architecture.
        """
        self.config = config
        set_seed(self.config.seed)
        
        self.layers: List[Layer] = []
        self._build_network()
        
        # Instantiate loss function
        self.loss_fn: Loss = get_loss(self.config.loss_function)
        
        # Instantiate optimizer
        self.optimizer: Optimizer = get_optimizer(
            self.config.optimizer, 
            self.config.learning_rate, 
            self.config.optimizer_params
        )

    def _build_network(self) -> None:
        """Builds layer list based on configuration."""
        layer_sizes = [self.config.input_dim] + self.config.hidden_layers + [self.config.output_dim]
        
        # Create each layer
        for i in range(len(layer_sizes) - 1):
            n_in = layer_sizes[i]
            n_out = layer_sizes[i+1]
            activation = self.config.activations[i]
            
            layer = Layer(
                n_in=n_in,
                n_out=n_out,
                activation_name=activation,
                initializer_name=self.config.initialization
            )
            self.layers.append(layer)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Runs the forward pass through the entire network.

        Args:
            X: Input dataset of shape (batch_size, input_dim).

        Returns:
            Network output array of shape (batch_size, output_dim).
        """
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> None:
        """Runs the backward pass through the entire network.

        Computes gradients for each layer and stores them in-place.

        Args:
            y_pred: Predicted class probabilities from the forward pass, shape (batch_size, output_dim).
            y_true: One-hot encoded ground truth labels, shape (batch_size, output_dim).
        """
        # 1. Compute loss gradient with respect to network prediction
        dA = self.loss_fn.derivative(y_pred, y_true)
        
        # 2. Propagate gradient backward layer-by-layer
        for layer in reversed(self.layers):
            dA = layer_backward(layer, dA)

    def update_parameters(self) -> None:
        """Updates network weights and biases using the compiled optimizer."""
        self.optimizer.step(self.layers)

    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Computes loss using the compiled loss function.

        Args:
            y_pred: Predicted class probabilities, shape (batch_size, output_dim).
            y_true: One-hot encoded true labels, shape (batch_size, output_dim).

        Returns:
            Average loss across batch.
        """
        return self.loss_fn.forward(y_pred, y_true)

    def load_parameters(self, params: List[Tuple[np.ndarray, np.ndarray]]) -> None:
        """Loads weights and biases directly into network layers.

        Args:
            params: List of tuples (weights, biases) for each layer.
        """
        if len(params) != len(self.layers):
            raise ValueError(
                f"Number of parameter tuples ({len(params)}) "
                f"does not match number of network layers ({len(self.layers)})."
            )
            
        for idx, (weights, biases) in enumerate(params):
            if weights.shape != self.layers[idx].weights.shape:
                raise ValueError(
                    f"Layer {idx} weights shape mismatch. "
                    f"Expected {self.layers[idx].weights.shape}, got {weights.shape}."
                )
            if biases.shape != self.layers[idx].biases.shape:
                raise ValueError(
                    f"Layer {idx} biases shape mismatch. "
                    f"Expected {self.layers[idx].biases.shape}, got {biases.shape}."
                )
                
            self.layers[idx].weights = weights.copy()
            self.layers[idx].biases = biases.copy()
