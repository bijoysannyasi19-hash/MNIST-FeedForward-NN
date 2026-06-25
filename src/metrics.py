"""Evaluation metrics calculated from scratch for classification models.

This module implements Accuracy, Precision, Recall, F1 Score, and Confusion Matrix
manually using NumPy. It includes support for macro-averaged and weighted-averaged metrics.
"""

import numpy as np
from typing import Dict, Tuple, Union, Any


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Computes the confusion matrix from scratch.

    Args:
        y_true: Ground truth target labels (integers), shape (n_samples,).
        y_pred: Predicted class labels (integers), shape (n_samples,).
        num_classes: Number of distinct classes (default is 10 for MNIST).

    Returns:
        A confusion matrix C of shape (num_classes, num_classes),
        where C[i, j] is the count of samples from class i predicted as class j.
    """
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes the classification accuracy score.

    Args:
        y_true: Ground truth target labels, shape (n_samples,).
        y_pred: Predicted class labels, shape (n_samples,).

    Returns:
        Accuracy as a float in range [0.0, 1.0].
    """
    if len(y_true) == 0:
        return 0.0
    return float(np.sum(y_true == y_pred) / len(y_true))


def classification_report(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    num_classes: int = 10
) -> Dict[str, Union[Dict[int, Dict[str, float]], Dict[str, float]]]:
    """Computes precision, recall, and F1-score for each class and averages.

    Args:
        y_true: Ground truth target labels, shape (n_samples,).
        y_pred: Predicted class labels, shape (n_samples,).
        num_classes: Number of classes.

    Returns:
        A dictionary report containing:
            - 'per_class': Dict of {class_id: {'precision', 'recall', 'f1-score', 'support'}}
            - 'macro': Dict of {'precision', 'recall', 'f1-score'}
            - 'weighted': Dict of {'precision', 'recall', 'f1-score'}
            - 'accuracy': Overall accuracy score.
    """
    cm = confusion_matrix(y_true, y_pred, num_classes)
    total_samples = len(y_true)
    
    per_class = {}
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0
    
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0

    for k in range(num_classes):
        # Diagonal element
        tp = cm[k, k]
        # Sum across column k excluding tp
        fp = np.sum(cm[:, k]) - tp
        # Sum across row k excluding tp
        fn = np.sum(cm[k, :]) - tp
        support = tp + fn
        
        # Calculate precision
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        # Calculate recall
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        # Calculate F1
        f1 = 2.0 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        per_class[k] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1-score": float(f1),
            "support": int(support)
        }
        
        # Sum up for macro averages
        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1
        
        # Sum up for weighted averages
        weighted_precision += precision * support
        weighted_recall += recall * support
        weighted_f1 += f1 * support

    # Macro averages
    macro_precision /= num_classes
    macro_recall /= num_classes
    macro_f1 /= num_classes
    
    # Weighted averages
    if total_samples > 0:
        weighted_precision /= total_samples
        weighted_recall /= total_samples
        weighted_f1 /= total_samples
    else:
        weighted_precision = 0.0
        weighted_recall = 0.0
        weighted_f1 = 0.0
        
    accuracy = accuracy_score(y_true, y_pred)
    
    return {
        "per_class": per_class,
        "macro": {
            "precision": macro_precision,
            "recall": macro_recall,
            "f1-score": macro_f1
        },
        "weighted": {
            "precision": weighted_precision,
            "recall": weighted_recall,
            "f1-score": weighted_f1
        },
        "accuracy": accuracy
    }


def print_classification_report(report: Dict[str, Any]) -> None:
    """Utility to print the classification report formatted as a table."""
    print(f"{'Class':<8} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
    print("-" * 56)
    
    per_class = report["per_class"]
    for k in sorted(per_class.keys()):
        metrics = per_class[k]
        print(
            f"{k:<8} | "
            f"{metrics['precision']:<10.4f} | "
            f"{metrics['recall']:<10.4f} | "
            f"{metrics['f1-score']:<10.4f} | "
            f"{metrics['support']:<8}"
        )
        
    print("-" * 56)
    print(f"{'Accuracy':<8} | {'':<10} | {'':<10} | {report['accuracy']:<10.4f} | {sum(per_class[k]['support'] for k in per_class)}")
    
    macro = report["macro"]
    print(
        f"{'Macro':<8} | "
        f"{macro['precision']:<10.4f} | "
        f"{macro['recall']:<10.4f} | "
        f"{macro['f1-score']:<10.4f} |"
    )
    
    weighted = report["weighted"]
    print(
        f"{'Weighted':<8} | "
        f"{weighted['precision']:<10.4f} | "
        f"{weighted['recall']:<10.4f} | "
        f"{weighted['f1-score']:<10.4f} |"
    )
