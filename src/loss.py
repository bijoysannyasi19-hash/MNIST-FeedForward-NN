"""Loss functions and their analytical derivatives for Neural Networks.

This module implements Categorical Cross-Entropy (CCE) and Mean Squared Error (MSE) 
loss functions along with their gradients with respect to network predictions.
"""

import numpy as np


class Loss:
    """Base class for all loss functions."""
    
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute the scalar loss value.

        Args:
            y_pred: Predicted class probabilities or logits, shape (batch_size, num_classes).
            y_true: One-hot encoded true labels, shape (batch_size, num_classes).

        Returns:
            The average loss value across the batch.
        """
        raise NotImplementedError("Forward pass must be implemented by subclasses.")

    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Compute the derivative of the loss with respect to the predictions y_pred.

        Args:
            y_pred: Predicted class probabilities or logits, shape (batch_size, num_classes).
            y_true: One-hot encoded true labels, shape (batch_size, num_classes).

        Returns:
            The analytical gradient of shape (batch_size, num_classes).
        """
        raise NotImplementedError("Derivative must be implemented by subclasses.")


class CategoricalCrossEntropy(Loss):
    """Categorical Cross-Entropy loss for multi-class classification.
    
    L = - (1 / m) * sum_i sum_k y_true_ik * log(y_pred_ik)
    """
    
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Computes CCE loss. Clips y_pred to prevent log(0) numerical instability."""
        m = y_pred.shape[0]
        # Clip predicted probabilities to prevent NaN/Inf when computing log
        y_pred_clipped = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
        # Compute cross-entropy sum
        loss = -np.sum(y_true * np.log(y_pred_clipped)) / m
        return float(loss)

    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Computes derivative of CCE loss: dL/dY_pred = - (1 / m) * (Y_true / Y_pred)."""
        m = y_pred.shape[0]
        # Clip predicted probabilities to avoid division by zero
        y_pred_clipped = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
        return - (y_true / y_pred_clipped) / m


class MeanSquaredError(Loss):
    """Mean Squared Error loss.
    
    L = (1 / (2 * m)) * sum_i sum_k (y_pred_ik - y_true_ik)^2
    """
    
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Computes MSE loss."""
        m = y_pred.shape[0]
        loss = np.sum((y_pred - y_true) ** 2) / (2.0 * m)
        return float(loss)

    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Computes derivative of MSE loss: dL/dY_pred = (1 / m) * (Y_pred - Y_true)."""
        m = y_pred.shape[0]
        return (y_pred - y_true) / m


def get_loss(loss_name: str) -> Loss:
    """Helper factory to retrieve the specified loss function by name.

    Args:
        loss_name: The name of the loss ('cce' or 'mse').

    Returns:
        An instance of a Loss class.
    """
    name = loss_name.lower()
    if name == "cce":
        return CategoricalCrossEntropy()
    elif name == "mse":
        return MeanSquaredError()
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")
