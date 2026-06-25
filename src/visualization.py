"""Visualization module for monitoring training and plotting neural network results.

This module provides functions to plot:
  - Training and validation loss curves.
  - Training and validation accuracy curves.
  - Confusion matrix heatmap.
  - Layer weight distribution histograms.
  - Image grids for random, correct, and incorrect predictions.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Optional
from src.forward import Layer


def plot_training_history(history: Dict[str, List[float]], save_path: Optional[str] = None) -> None:
    """Plots training and validation loss and accuracy curves side-by-side.

    Args:
        history: Dictionary containing lists of 'train_loss', 'val_loss',
                 'train_acc', and 'val_acc'.
        save_path: Optional path to save the generated figure.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # 1. Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss", color="#1f77b4", linewidth=2)
    plt.plot(epochs, history["val_loss"], label="Val Loss", color="#ff7f0e", linewidth=2)
    plt.title("Loss vs. Epochs", fontsize=14, fontweight="bold")
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    
    # 2. Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train Accuracy", color="#2ca02c", linewidth=2)
    plt.plot(epochs, history["val_acc"], label="Val Accuracy", color="#d62728", linewidth=2)
    plt.title("Accuracy vs. Epochs", fontsize=14, fontweight="bold")
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved training history plot to: {save_path}")
    plt.show()
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray, 
    class_names: List[str], 
    save_path: Optional[str] = None
) -> None:
    """Plots the confusion matrix as a heatmap.

    Args:
        cm: Confusion matrix of shape (num_classes, num_classes).
        class_names: List of names for the classes.
        save_path: Optional path to save the generated figure.
    """
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix", fontsize=16, fontweight="bold")
    plt.colorbar()
    
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, fontsize=11)
    plt.yticks(tick_marks, class_names, fontsize=11)
    
    # Annotate cell counts in the matrix
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10
            )
            
    plt.ylabel("True Class", fontsize=13)
    plt.xlabel("Predicted Class", fontsize=13)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved confusion matrix plot to: {save_path}")
    plt.show()
    plt.close()


def plot_weight_distribution(layers: List[Layer], save_path: Optional[str] = None) -> None:
    """Plots the histograms of weight distributions for all network layers.

    Args:
        layers: List of Layer instances from the model.
        save_path: Optional path to save the generated figure.
    """
    num_layers = len(layers)
    plt.figure(figsize=(5 * num_layers, 4))
    
    for idx, layer in enumerate(layers):
        plt.subplot(1, num_layers, idx + 1)
        weights_flat = layer.weights.flatten()
        
        # Calculate statistics
        mean = np.mean(weights_flat)
        std = np.std(weights_flat)
        
        plt.hist(weights_flat, bins=50, color="#17becf", edgecolor="black", alpha=0.7)
        plt.title(f"Layer {idx + 1} Weights\n{layer.activation_name.upper()}", fontsize=12, fontweight="bold")
        plt.xlabel("Weight Value", fontsize=10)
        plt.ylabel("Count", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.5)
        
        # Add stats text box
        stats_text = f"Mean: {mean:.4f}\nStd: {std:.4f}"
        plt.text(
            0.05, 0.95, stats_text, transform=plt.gca().transAxes,
            fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
        )
        
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved weight distribution plot to: {save_path}")
    plt.show()
    plt.close()


def plot_predictions_grid(
    images: np.ndarray, 
    true_labels: np.ndarray, 
    pred_labels: np.ndarray, 
    confidence_scores: np.ndarray,
    grid_title: str = "Predictions",
    num_rows: int = 3,
    num_cols: int = 3,
    save_path: Optional[str] = None
) -> None:
    """Plots a grid of images with predicted/true labels and confidence scores.

    Color codes titles: green for correct predictions, red for wrong.

    Args:
        images: Flattened image array of shape (num_samples, 784).
        true_labels: Ground truth labels (integers) of shape (num_samples,).
        pred_labels: Predicted labels (integers) of shape (num_samples,).
        confidence_scores: Probabilities of the predicted class, shape (num_samples,).
        grid_title: Title of the main plot.
        num_rows: Number of rows in grid.
        num_cols: Number of columns in grid.
        save_path: Optional path to save the generated figure.
    """
    total_images = num_rows * num_cols
    if len(images) < total_images:
        print(f"Warning: Only {len(images)} images provided for a {num_rows}x{num_cols} grid.")
        total_images = len(images)
        
    plt.figure(figsize=(12, 10))
    plt.suptitle(grid_title, fontsize=16, fontweight="bold", y=0.98)
    
    for i in range(total_images):
        plt.subplot(num_rows, num_cols, i + 1)
        # Reshape flattened 784 array to 28x28 for display
        img = images[i].reshape(28, 28)
        plt.imshow(img, cmap="gray")
        plt.axis("off")
        
        true_lbl = true_labels[i]
        pred_lbl = pred_labels[i]
        conf = confidence_scores[i] * 100.0
        
        is_correct = true_lbl == pred_lbl
        color = "green" if is_correct else "red"
        
        plt.title(
            f"Pred: {pred_lbl} ({conf:.1f}%)\nTrue: {true_lbl}", 
            color=color, 
            fontsize=10, 
            fontweight="bold"
        )
        
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved prediction grid plot to: {save_path}")
    plt.show()
    plt.close()
