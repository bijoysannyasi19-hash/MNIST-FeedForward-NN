"""Configuration module for MNIST Feedforward Neural Network.

This module defines data structures to represent the network architecture, 
hyperparameters, and environment settings. Using dataclasses ensures 
type safety and ease of configuration for the training pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class NetworkConfig:
    """Configuration class for Neural Network architecture and training hyperparameters."""
    # Data & Architecture
    input_dim: int = 784          # 28x28 flattened MNIST images
    hidden_layers: List[int] = field(default_factory=lambda: [256, 128])
    output_dim: int = 10           # 10 output classes (digits 0-9)
    
    # Activations per layer
    # Length of activations must match len(hidden_layers) + 1 (for output)
    # Choices: 'relu', 'sigmoid', 'softmax'
    activations: List[str] = field(default_factory=lambda: ["relu", "relu", "softmax"])
    
    # Initialization Method
    # Choices: 'random', 'xavier', 'he'
    initialization: str = "he"
    
    # Loss Function
    # Choices: 'cce' (categorical cross-entropy), 'mse' (mean squared error)
    loss_function: str = "cce"
    
    # Optimization Parameters
    # Choices: 'sgd', 'momentum', 'adam'
    optimizer: str = "adam"
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 100
    
    # Hyperparameters for optimizers
    optimizer_params: Dict[str, Any] = field(default_factory=lambda: {
        "momentum": 0.9,          # for momentum optimizer
        "beta1": 0.9,             # for Adam first moment coefficient
        "beta2": 0.999,           # for Adam second moment coefficient
        "epsilon": 1e-8           # for Adam numerical stability
    })
    
    # Regularization
    l2_reg: float = 0.0           # L2 regularization strength (optional extension)
    
    # Early Stopping
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 1e-4
    
    # Reproducibility
    seed: int = 42
    
    def __post_init__(self) -> None:
        """Validates configuration parameters after initialization."""
        # Validate layer/activation matching
        num_layers = len(self.hidden_layers) + 1
        if len(self.activations) != num_layers:
            raise ValueError(
                f"Number of activations ({len(self.activations)}) must equal "
                f"number of hidden layers + output layer ({num_layers})."
            )
            
        # Validate choices
        valid_initializations = {"random", "xavier", "he"}
        if self.initialization.lower() not in valid_initializations:
            raise ValueError(
                f"Invalid initialization method: {self.initialization}. "
                f"Choose from: {valid_initializations}"
            )
            
        valid_losses = {"cce", "mse"}
        if self.loss_function.lower() not in valid_losses:
            raise ValueError(
                f"Invalid loss function: {self.loss_function}. "
                f"Choose from: {valid_losses}"
            )
            
        valid_optimizers = {"sgd", "momentum", "adam"}
        if self.optimizer.lower() not in valid_optimizers:
            raise ValueError(
                f"Invalid optimizer: {self.optimizer}. "
                f"Choose from: {valid_optimizers}"
            )
            
        # Verify specific layer activations
        for act in self.activations:
            valid_activations = {"relu", "sigmoid", "softmax"}
            if act.lower() not in valid_activations:
                raise ValueError(
                    f"Invalid activation function: {act}. "
                    f"Choose from: {valid_activations}"
                )
