"""Data Loader module for downloading, caching, and batching the MNIST dataset.

This module fetches the MNIST dataset using Scikit-Learn (or loads it from a local cache),
performs train/validation/test splitting, and provides an iterable DataLoader
supporting batch shuffling.
"""

import os
import ssl
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from typing import Tuple, Generator

# Disable SSL verification to fix fetch_openml error on some Windows setups
ssl._create_default_https_context = ssl._create_unverified_context


class MNISTDataLoader:
    """Handles fetching, caching, splitting, and mini-batch generation for the MNIST dataset."""

    def __init__(self, data_dir: str = "data") -> None:
        """Initializes the data loader.

        Args:
            data_dir: Path to directory where MNIST data is cached.
        """
        self.data_dir = data_dir
        self.cache_path = os.path.join(data_dir, "mnist.npz")
        
        # Create data directory if it doesn't exist
        os.makedirs(self.data_dir, exist_ok=True)

    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Loads MNIST dataset, splits it into train/validation/test sets, and caches it locally.

        Splits 70,000 samples into:
          - Train: 55,000
          - Validation: 5,000
          - Test: 10,000

        Returns:
            X_train, y_train, X_val, y_val, X_test, y_test as numpy arrays.
            Inputs are raw unsigned integers in range [0, 255].
            Labels are class indices in range [0, 9].
        """
        if os.path.exists(self.cache_path):
            print(f"Loading MNIST dataset from local cache: {self.cache_path}...")
            with np.load(self.cache_path) as data:
                X_train = data["X_train"]
                y_train = data["y_train"]
                X_val = data["X_val"]
                y_val = data["y_val"]
                X_test = data["X_test"]
                y_test = data["y_test"]
            return X_train, y_train, X_val, y_val, X_test, y_test

        print("MNIST cache not found. Downloading MNIST from OpenML (this may take a minute)...")
        # fetch_openml returns images as flattened (70000, 784) and labels as strings
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X = mnist.data.astype(np.uint8)
        y = mnist.target.astype(np.uint8)

        # First split off the test set (10,000 samples)
        # 60,000 for train + validation, 10,000 for test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=10000, random_state=42, stratify=y
        )

        # Second split train set into train and validation (55,000 train, 5,000 validation)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=5000, random_state=42, stratify=y_temp
        )

        # Cache the arrays locally to speed up future runs
        print(f"Caching dataset to {self.cache_path}...")
        np.savez_compressed(
            self.cache_path,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test
        )

        return X_train, y_train, X_val, y_val, X_test, y_test


class DataLoader:
    """Iterable data loader that feeds mini-batches of features and targets."""

    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int = 64, shuffle: bool = True) -> None:
        """Initializes the DataLoader.

        Args:
            X: Input features array of shape (num_samples, num_features).
            y: Target labels array of shape (num_samples, ...).
            batch_size: Size of mini-batches.
            shuffle: If True, shuffles the data at the start of each pass.
        """
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = X.shape[0]

    def __len__(self) -> int:
        """Returns the number of batches in an epoch."""
        return int(np.ceil(self.num_samples / self.batch_size))

    def get_batches(self) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generates mini-batches of data.

        Yields:
            Tuple of (X_batch, y_batch).
        """
        indices = np.arange(self.num_samples)
        if self.shuffle:
            np.random.shuffle(indices)

        for start_idx in range(0, self.num_samples, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.num_samples)
            batch_indices = indices[start_idx:end_idx]
            yield self.X[batch_indices], self.y[batch_indices]
