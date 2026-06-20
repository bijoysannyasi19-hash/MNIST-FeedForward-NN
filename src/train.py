"""Training orchestration module for the MNIST Feedforward Neural Network.

This module implements the train_model function, which handles batch iteration,
epoch metric reporting, validation checking, early stopping, and model checkpointing.
"""

import os
import numpy as np
from typing import Dict, List, Any
from src.config import NetworkConfig
from src.model import NeuralNetwork
from src.data_loader import DataLoader
from src.preprocessing import one_hot_encode
from src.metrics import accuracy_score
from src.utils import save_model


def train_model(
    model: NeuralNetwork,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_dir: str = "models/best_model"
) -> Dict[str, List[float]]:
    """Trains the neural network using mini-batch gradient descent.

    Implements early stopping and saves the best model checkpoint.

    Args:
        model: An instance of NeuralNetwork.
        X_train: Training features, normalized, shape (55000, 784).
        y_train: Training labels, integers, shape (55000,).
        X_val: Validation features, normalized, shape (5000, 784).
        y_val: Validation labels, integers, shape (5000,).
        model_dir: Directory where the best model checkpoint is saved.

    Returns:
        A dictionary containing historical training/validation losses and accuracies.
    """
    config = model.config
    
    # 1. One-hot encode targets for loss and backprop calculations
    y_train_oh = one_hot_encode(y_train, config.output_dim)
    y_val_oh = one_hot_encode(y_val, config.output_dim)
    
    # Initialize history tracking dictionaries
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }
    
    # Initialize early stopping states
    best_val_loss = float("inf")
    patience_counter = 0
    best_weights_biases: List[Any] = []
    
    print("=" * 80)
    print(f"Starting network training for up to {config.epochs} epochs...")
    print(f"Optimizer: {config.optimizer.upper()} | Learning Rate: {config.learning_rate} | Batch Size: {config.batch_size}")
    print(f"Architecture: Input({config.input_dim}) -> Hidden{config.hidden_layers} -> Output({config.output_dim})")
    print("=" * 80)
    
    for epoch in range(1, config.epochs + 1):
        # 2. Instantiate DataLoader for current epoch
        data_loader = DataLoader(X_train, y_train_oh, batch_size=config.batch_size, shuffle=True)
        
        batch_losses = []
        for X_batch, y_batch in data_loader.get_batches():
            # Forward propagation
            y_pred_batch = model.forward(X_batch)
            
            # Loss computation
            loss = model.compute_loss(y_pred_batch, y_batch)
            batch_losses.append(loss)
            
            # Backward propagation (calculates gradients)
            model.backward(y_pred_batch, y_batch)
            
            # Optimizer parameter update step
            model.update_parameters()
            
        # 3. Evaluate epoch performance on entire Train/Validation sets
        # Train metrics (evaluate on full set at epoch end)
        y_pred_train = model.forward(X_train)
        epoch_train_loss = model.compute_loss(y_pred_train, y_train_oh)
        train_preds = np.argmax(y_pred_train, axis=1)
        epoch_train_acc = accuracy_score(y_train, train_preds)
        
        # Validation metrics
        y_pred_val = model.forward(X_val)
        epoch_val_loss = model.compute_loss(y_pred_val, y_val_oh)
        val_preds = np.argmax(y_pred_val, axis=1)
        epoch_val_acc = accuracy_score(y_val, val_preds)
        
        # Store metrics in history
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_acc"].append(epoch_val_acc)
        
        # 4. Print epoch summary
        print(
            f"Epoch {epoch:03d}/{config.epochs:03d} | "
            f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc * 100:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc * 100:.2f}%"
        )
        
        # 5. Check early stopping and save best checkpoint
        if epoch_val_loss < (best_val_loss - config.early_stopping_min_delta):
            best_val_loss = epoch_val_loss
            patience_counter = 0
            
            # Cache the best weights and biases in-memory
            best_weights_biases = [(layer.weights.copy(), layer.biases.copy()) for layer in model.layers]
            
            # Save the best model to disk
            save_model(model_dir, model.layers, config)
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                print(f"\n[Early Stopping] Validation loss failed to improve for {config.early_stopping_patience} epochs.")
                print(f"Restoring best weights from epoch with validation loss: {best_val_loss:.6f}")
                break
                
    # 6. Restore optimal model parameters to network
    if best_weights_biases:
        model.load_parameters(best_weights_biases)
        
    print("\nTraining completed.")
    print("=" * 80)
    return history
