"""Activation functions and their analytical derivatives for Neural Networks.

This module implements Sigmoid, ReLU, and Softmax activations with element-wise 
matrix operations using NumPy. All functions are designed to handle 2D batch 
matrices of shape (batch_size, num_features).
"""

import numpy as np


class Activation:
    """Base class for all activation functions."""
    
    def forward(self, Z: np.ndarray) -> np.ndarray:
        """Compute the forward pass of the activation function.

        Args:
            Z: Input pre-activation numpy array of shape (batch_size, num_features).

        Returns:
            Activated outputs of shape (batch_size, num_features).
        """
        raise NotImplementedError("Forward pass must be implemented by subclasses.")

    def derivative(self, Z: np.ndarray, A: np.ndarray) -> np.ndarray:
        """Compute the derivative of the activation function with respect to the input Z.

        Args:
            Z: Input pre-activation numpy array of shape (batch_size, num_features).
            A: Post-activation numpy array of shape (batch_size, num_features),
               which is the result of forward(Z). Providing A avoids redundant computation.

        Returns:
            The analytical gradient of shape (batch_size, num_features).
        """
        raise NotImplementedError("Derivative must be implemented by subclasses.")


class Sigmoid(Activation):
    """Sigmoid activation function: f(z) = 1 / (1 + exp(-z))."""

    def forward(self, Z: np.ndarray) -> np.ndarray:
        """Applies sigmoid activation to the input array element-wise."""
        # Clip input values to prevent overflow under large negative values
        Z_clipped = np.clip(Z, -500, 500)
        return 1.0 / (1.0 + np.exp(-Z_clipped))

    def derivative(self, Z: np.ndarray, A: np.ndarray) -> np.ndarray:
        """Computes the element-wise derivative: f'(z) = f(z) * (1 - f(z))."""
        return A * (1.0 - A)


class ReLU(Activation):
    """Rectified Linear Unit activation function: f(z) = max(0, z)."""

    def forward(self, Z: np.ndarray) -> np.ndarray:
        """Applies ReLU activation element-wise."""
        return np.maximum(0.0, Z)

    def derivative(self, Z: np.ndarray, A: np.ndarray) -> np.ndarray:
        """Computes the element-wise derivative: f'(z) = 1 if z > 0 else 0."""
        # Using Z <= 0 because it evaluates the pre-activation threshold directly
        # and works even if A is slightly modified by floating point noise.
        grad = np.ones_like(Z)
        grad[Z <= 0.0] = 0.0
        return grad


class Softmax(Activation):
    """Softmax activation function. Maps input logits to a probability distribution."""

    def forward(self, Z: np.ndarray) -> np.ndarray:
        """Applies Softmax row-wise.

        Supports batch inputs of shape (batch_size, num_classes).
        Subtracts the maximum value per row for numerical stability.
        """
        # Subtract max element for each row (sample) to prevent overflow
        max_z = np.max(Z, axis=1, keepdims=True)
        exp_z = np.exp(Z - max_z)
        sum_exp_z = np.sum(exp_z, axis=1, keepdims=True)
        return exp_z / sum_exp_z

    def derivative(self, Z: np.ndarray, A: np.ndarray) -> np.ndarray:
        """Computes the general Jacobian-based derivative for backpropagation.

        This computes the derivative of the loss with respect to Z, given a post-activation
        gradient dA. Note that in practice, we usually receive the incoming gradient dA
        during backward propagation.
        
        Since Softmax is a vector-to-vector function, we implement the matrix product:
        dZ = dA * A - A * row_sum(dA * A).
        
        Args:
            Z: Input pre-activation numpy array.
            A: Softmax output (post-activation array) from forward pass.
            
        Returns:
            The analytical gradient. This class assumes standard chain rule propagates
            dZ using the incoming gradient which can be passed to another custom function
            or calculated in the backward pass. Here, we implement the Jacobian-vector product
            placeholder where dA is assumed to be passed or calculated.
        """
        # Because the generic derivative of Softmax requires the incoming gradient dA,
        # we will handle the actual backpropagation step in the Backward module
        # where we have access to dA, or compute it combined with the loss function.
        # This function returns a dummy gradient that warns of this, or we can implement
        # the Jacobian multiplication directly if dA is provided. Since this method interface
        # takes only Z and A, we implement a helper method `backward_step` below for
        # Softmax specifically, and return a simple derivative placeholder here.
        raise NotImplementedError(
            "Softmax derivative depends on the incoming gradient dA. "
            "Use Softmax.backward_step(dA, A) instead."
        )

    @staticmethod
    def backward_step(dA: np.ndarray, A: np.ndarray) -> np.ndarray:
        """Performs the backward step for Softmax activation.

        Computes the Jacobian-vector product:
        dZ = dA * A - A * sum(dA * A, axis=1, keepdims=True)

        Args:
            dA: Gradient of the loss with respect to post-activations (batch_size, num_classes).
            A: Post-activation output of Softmax forward pass (batch_size, num_classes).

        Returns:
            dZ: Gradient of the loss with respect to pre-activations (batch_size, num_classes).
        """
        # Row-wise sum of (dA * A)
        sum_da_a = np.sum(dA * A, axis=1, keepdims=True)
        # Gradient dZ
        dZ = A * (dA - sum_da_a)
        return dZ
