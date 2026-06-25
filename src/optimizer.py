"""Optimization algorithms for parameter updates in Neural Networks.

This module implements:
  - SGDOptimizer (Vanilla, Mini-batch, Batch Gradient Descent)
  - MomentumOptimizer
  - AdamOptimizer (Adaptive Moment Estimation)
  
Each optimizer class updates weights and biases in-place for a list of Layer objects.
"""

import numpy as np
from typing import List, Dict
from src.forward import Layer


class Optimizer:
    """Base class for all network parameter optimizers."""

    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate

    def step(self, layers: List[Layer]) -> None:
        """Performs a single parameter update step for all layers.

        Args:
            layers: List of Layer instances containing parameters and gradients.
        """
        raise NotImplementedError("Step method must be implemented by subclasses.")


class SGDOptimizer(Optimizer):
    """Stochastic / Mini-Batch Gradient Descent Optimizer."""

    def step(self, layers: List[Layer]) -> None:
        for layer in layers:
            if layer.dW is None or layer.db is None:
                continue
            
            # W = W - lr * dW
            layer.weights -= self.learning_rate * layer.dW
            # b = b - lr * db
            layer.biases -= self.learning_rate * layer.db


class MomentumOptimizer(Optimizer):
    """Gradient Descent Optimizer with Momentum."""

    def __init__(self, learning_rate: float, momentum: float = 0.9) -> None:
        super().__init__(learning_rate)
        self.momentum = momentum
        # Velocity caches: maps layer object ID to velocity arrays
        self.v_w: Dict[int, np.ndarray] = {}
        self.v_b: Dict[int, np.ndarray] = {}

    def step(self, layers: List[Layer]) -> None:
        for layer in layers:
            if layer.dW is None or layer.db is None:
                continue
            
            layer_id = id(layer)
            
            # Initialize velocities if not present
            if layer_id not in self.v_w:
                self.v_w[layer_id] = np.zeros_like(layer.weights)
                self.v_b[layer_id] = np.zeros_like(layer.biases)
                
            # Update velocities: v = momentum * v + dW
            self.v_w[layer_id] = self.momentum * self.v_w[layer_id] + layer.dW
            self.v_b[layer_id] = self.momentum * self.v_b[layer_id] + layer.db
            
            # Update parameters: W = W - lr * v
            layer.weights -= self.learning_rate * self.v_w[layer_id]
            layer.biases -= self.learning_rate * self.v_b[layer_id]


class AdamOptimizer(Optimizer):
    """Adam (Adaptive Moment Estimation) Optimizer."""

    def __init__(
        self, 
        learning_rate: float = 0.001, 
        beta1: float = 0.9, 
        beta2: float = 0.999, 
        epsilon: float = 1e-8
    ) -> None:
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0  # Timestep counter
        
        # Exponentially decaying average of gradients (first moment)
        self.m_w: Dict[int, np.ndarray] = {}
        self.m_b: Dict[int, np.ndarray] = {}
        
        # Exponentially decaying average of squared gradients (second moment)
        self.v_w: Dict[int, np.ndarray] = {}
        self.v_b: Dict[int, np.ndarray] = {}

    def step(self, layers: List[Layer]) -> None:
        self.t += 1
        
        for layer in layers:
            if layer.dW is None or layer.db is None:
                continue
                
            layer_id = id(layer)
            
            # Initialize moment vectors if not present
            if layer_id not in self.m_w:
                self.m_w[layer_id] = np.zeros_like(layer.weights)
                self.m_b[layer_id] = np.zeros_like(layer.biases)
                self.v_w[layer_id] = np.zeros_like(layer.weights)
                self.v_b[layer_id] = np.zeros_like(layer.biases)
                
            # 1. Update biased first moment estimates
            self.m_w[layer_id] = self.beta1 * self.m_w[layer_id] + (1 - self.beta1) * layer.dW
            self.m_b[layer_id] = self.beta1 * self.m_b[layer_id] + (1 - self.beta1) * layer.db
            
            # 2. Update biased second raw moment estimates
            self.v_w[layer_id] = self.beta2 * self.v_w[layer_id] + (1 - self.beta2) * (layer.dW ** 2)
            self.v_b[layer_id] = self.beta2 * self.v_b[layer_id] + (1 - self.beta2) * (layer.db ** 2)
            
            # 3. Compute bias-corrected first moment estimates
            m_w_corrected = self.m_w[layer_id] / (1.0 - self.beta1 ** self.t)
            m_b_corrected = self.m_b[layer_id] / (1.0 - self.beta1 ** self.t)
            
            # 4. Compute bias-corrected second raw moment estimates
            v_w_corrected = self.v_w[layer_id] / (1.0 - self.beta2 ** self.t)
            v_b_corrected = self.v_b[layer_id] / (1.0 - self.beta2 ** self.t)
            
            # 5. Update weights and biases
            layer.weights -= (self.learning_rate / (np.sqrt(v_w_corrected) + self.epsilon)) * m_w_corrected
            layer.biases -= (self.learning_rate / (np.sqrt(v_b_corrected) + self.epsilon)) * m_b_corrected


def get_optimizer(optimizer_name: str, learning_rate: float, params: dict) -> Optimizer:
    """Helper factory to retrieve the specified optimizer by name.

    Args:
        optimizer_name: The name of the optimizer ('sgd', 'momentum', 'adam').
        learning_rate: Learning rate for parameters updates.
        params: Optimizer specific parameters (momentum, beta1, beta2, epsilon).

    Returns:
        An instance of an Optimizer class.
    """
    name = optimizer_name.lower()
    if name == "sgd":
        return SGDOptimizer(learning_rate)
    elif name == "momentum":
        momentum_val = params.get("momentum", 0.9)
        return MomentumOptimizer(learning_rate, momentum=momentum_val)
    elif name == "adam":
        beta1 = params.get("beta1", 0.9)
        beta2 = params.get("beta2", 0.999)
        epsilon = params.get("epsilon", 1e-8)
        return AdamOptimizer(learning_rate, beta1=beta1, beta2=beta2, epsilon=epsilon)
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_name}")
