"""Utility functions for network serialization, seed setting, and directory management.

This module provides tools to:
  - Set global random seeds for reproducibility.
  - Save model weights, biases, and configuration to disk.
  - Load model weights, biases, and configuration from disk.
"""

import os
import json
import random
import numpy as np
from typing import List, Dict, Any, Tuple
from src.config import NetworkConfig
from src.forward import Layer


def set_seed(seed: int = 42) -> None:
    """Sets random seeds for reproducibility.

    Args:
        seed: The integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    # Note: If we were using other libraries, we'd set their seeds here.


def save_model(
    model_dir: str, 
    layers: List[Layer], 
    config: NetworkConfig
) -> None:
    """Saves model parameters (weights & biases) and configuration to disk.

    Creates two files in the model directory:
      - config.json: Network hyperparameters and structure.
      - weights_biases.npz: Layer weights and biases.

    Args:
        model_dir: Path to directory where the model will be saved.
        layers: List of Layer instances.
        config: NetworkConfig configuration instance.
    """
    os.makedirs(model_dir, exist_ok=True)
    
    # 1. Save configuration as JSON
    config_dict = {
        "input_dim": config.input_dim,
        "hidden_layers": config.hidden_layers,
        "output_dim": config.output_dim,
        "activations": config.activations,
        "initialization": config.initialization,
        "loss_function": config.loss_function,
        "optimizer": config.optimizer,
        "learning_rate": config.learning_rate,
        "batch_size": config.batch_size,
        "epochs": config.epochs,
        "l2_reg": config.l2_reg
    }
    
    config_path = os.path.join(model_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=4)
        
    # 2. Save weights and biases in a single compressed .npz file
    params_dict = {}
    for idx, layer in enumerate(layers):
        params_dict[f"w_{idx}"] = layer.weights
        params_dict[f"b_{idx}"] = layer.biases
        
    weights_path = os.path.join(model_dir, "weights_biases.npz")
    np.savez_compressed(weights_path, **params_dict)
    print(f"Model successfully saved to: {model_dir}")


def load_model(model_dir: str) -> Tuple[NetworkConfig, List[Tuple[np.ndarray, np.ndarray]]]:
    """Loads model configuration and parameters (weights & biases) from disk.

    Args:
        model_dir: Path to directory containing config.json and weights_biases.npz.

    Returns:
        A tuple of:
          - config: Reconstructed NetworkConfig instance.
          - params: List of tuples (weights, biases) for each layer.
    """
    config_path = os.path.join(model_dir, "config.json")
    weights_path = os.path.join(model_dir, "weights_biases.npz")
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights file not found: {weights_path}")
        
    # 1. Load configuration
    with open(config_path, "r") as f:
        config_dict = json.load(f)
        
    config = NetworkConfig(
        input_dim=config_dict["input_dim"],
        hidden_layers=config_dict["hidden_layers"],
        output_dim=config_dict["output_dim"],
        activations=config_dict["activations"],
        initialization=config_dict["initialization"],
        loss_function=config_dict["loss_function"],
        optimizer=config_dict["optimizer"],
        learning_rate=config_dict["learning_rate"],
        batch_size=config_dict["batch_size"],
        epochs=config_dict["epochs"],
        l2_reg=config_dict["l2_reg"]
    )
    
    # 2. Load weights and biases
    params: List[Tuple[np.ndarray, np.ndarray]] = []
    with np.load(weights_path) as data:
        # Sort keys to ensure layers are loaded in order (w_0, b_0, w_1, b_1, etc.)
        num_layers = len(config.hidden_layers) + 1
        for idx in range(num_layers):
            w_key = f"w_{idx}"
            b_key = f"b_{idx}"
            if w_key not in data or b_key not in data:
                raise KeyError(f"Expected layer key {w_key} or {b_key} not found in weights archive.")
            params.append((data[w_key], data[b_key]))
            
    print(f"Model successfully loaded from: {model_dir}")
    return config, params
