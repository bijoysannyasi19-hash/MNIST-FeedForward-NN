"""Inference pipeline for predicting digit classes on MNIST images.

This module provides functions to make predictions on single images or batch inputs,
retrieve confidence scores, and run predictions using models loaded from disk.
"""

import numpy as np
from typing import Tuple, Dict, Any, List
from src.config import NetworkConfig
from src.model import NeuralNetwork
from src.preprocessing import normalize_images
from src.utils import load_model


class Predictor:
    """Handles loading saved models and running inference on MNIST images."""

    def __init__(self, model_dir: str) -> None:
        """Initializes the predictor by loading a saved model.

        Args:
            model_dir: Directory containing config.json and weights_biases.npz.
        """
        # Load configuration and parameter arrays
        self.config, params = load_model(model_dir)
        
        # Instantiate and compile the network structure
        self.model = NeuralNetwork(self.config)
        
        # Populate the model layers with loaded weights and biases
        self.model.load_parameters(params)

    def predict_batch(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predicts classes and confidence scores for a batch of images.

        Args:
            X: Input images of shape (batch_size, 784), raw or normalized.

        Returns:
            A tuple of:
              - pred_labels: Array of predicted integer classes (batch_size,).
              - confidence_scores: Array of prediction confidence values in [0, 1] (batch_size,).
              - probs: Complete probability distribution matrix (batch_size, 10).
        """
        # Ensure images are normalized
        if X.dtype == np.uint8 or np.max(X) > 1.0:
            X_normalized = normalize_images(X)
        else:
            X_normalized = X

        # Run forward pass
        probs = self.model.forward(X_normalized)
        
        # Determine labels and confidence values
        pred_labels = np.argmax(probs, axis=1)
        confidence_scores = np.max(probs, axis=1)
        
        return pred_labels, confidence_scores, probs

    def predict_single(self, image: np.ndarray) -> Dict[str, Any]:
        """Predicts the digit class for a single image.

        Args:
            image: Flattened image of shape (784,) or 2D image (28, 28).

        Returns:
            A dictionary containing:
              - 'prediction': Predicted digit (0-9).
              - 'confidence': Confidence score of the prediction (float).
              - 'probabilities': Complete list of class probabilities (length 10).
        """
        # Flatten image if 2D
        if len(image.shape) == 2:
            image_flat = image.flatten()
        else:
            image_flat = image
            
        # Reshape to batch size of 1: (1, 784)
        X_batch = np.expand_dims(image_flat, axis=0)
        
        pred_labels, confidences, probs = self.predict_batch(X_batch)
        
        return {
            "prediction": int(pred_labels[0]),
            "confidence": float(confidences[0]),
            "probabilities": probs[0].tolist()
        }
