"""Main CLI orchestrator for training, evaluating, and predicting with the Feedforward Neural Network.

This script binds the data loading, preprocessing, model initialization, training, 
evaluation, and visualization modules together using argparse CLI arguments.
"""

import os
import argparse
import numpy as np
from src.config import NetworkConfig
from src.data_loader import MNISTDataLoader
from src.preprocessing import normalize_images, one_hot_encode
from src.model import NeuralNetwork
from src.train import train_model
from src.predict import Predictor
from src.metrics import classification_report, print_classification_report, confusion_matrix
from src.visualization import (
    plot_training_history, 
    plot_confusion_matrix, 
    plot_weight_distribution, 
    plot_predictions_grid
)


def run_training(config: NetworkConfig, data_dir: str, model_dir: str, results_dir: str) -> None:
    """Orchestrates data loading, preprocessing, model setup, and network training."""
    # 1. Load data
    loader = MNISTDataLoader(data_dir)
    X_train, y_train, X_val, y_val, X_test, y_test = loader.load_data()
    
    # 2. Normalize inputs
    X_train_norm = normalize_images(X_train)
    X_val_norm = normalize_images(X_val)
    
    # 3. Instantiate model
    model = NeuralNetwork(config)
    
    # 4. Train model
    history = train_model(
        model=model,
        X_train=X_train_norm,
        y_train=y_train,
        X_val=X_val_norm,
        y_val=y_val,
        model_dir=model_dir
    )
    
    # 5. Save training history plots
    os.makedirs(results_dir, exist_ok=True)
    history_plot_path = os.path.join(results_dir, "training_history.png")
    plot_training_history(history, save_path=history_plot_path)


def run_evaluation(model_dir: str, data_dir: str, results_dir: str) -> None:
    """Loads saved model, runs prediction on Test Set, and saves metrics/plots."""
    # 1. Load test data
    loader = MNISTDataLoader(data_dir)
    _, _, _, _, X_test, y_test = loader.load_data()
    X_test_norm = normalize_images(X_test)
    
    # 2. Load model predictor
    predictor = Predictor(model_dir)
    
    print("\nEvaluating model on the Test Set (10,000 samples)...")
    # 3. Predict on test set
    pred_labels, confidences, probs = predictor.predict_batch(X_test_norm)
    
    # 4. Calculate metrics report from scratch
    report = classification_report(y_test, pred_labels, predictor.config.output_dim)
    
    print("\n=================== CLASSIFICATION REPORT (TEST SET) ===================")
    print_classification_report(report)
    print("========================================================================\n")
    
    # 5. Plot confusion matrix
    os.makedirs(results_dir, exist_ok=True)
    cm = confusion_matrix(y_test, pred_labels, predictor.config.output_dim)
    class_names = [str(i) for i in range(predictor.config.output_dim)]
    
    cm_plot_path = os.path.join(results_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, save_path=cm_plot_path)
    
    # 6. Plot weight distributions
    weights_plot_path = os.path.join(results_dir, "weight_distributions.png")
    plot_weight_distribution(predictor.model.layers, save_path=weights_plot_path)


def run_prediction_demos(model_dir: str, data_dir: str, results_dir: str) -> None:
    """Visualizes grids of random, correct, and incorrect predictions."""
    # 1. Load test data
    loader = MNISTDataLoader(data_dir)
    _, _, _, _, X_test, y_test = loader.load_data()
    X_test_norm = normalize_images(X_test)
    
    # 2. Load model predictor
    predictor = Predictor(model_dir)
    pred_labels, confidences, _ = predictor.predict_batch(X_test_norm)
    
    os.makedirs(results_dir, exist_ok=True)
    
    # 3. Create a grid of random predictions
    random_indices = np.random.choice(len(X_test), size=9, replace=False)
    plot_predictions_grid(
        images=X_test[random_indices],
        true_labels=y_test[random_indices],
        pred_labels=pred_labels[random_indices],
        confidence_scores=confidences[random_indices],
        grid_title="Random Test Set Predictions",
        save_path=os.path.join(results_dir, "predictions_random.png")
    )
    
    # 4. Create a grid of correct predictions
    correct_indices = np.where(pred_labels == y_test)[0]
    if len(correct_indices) >= 9:
        selected_correct = np.random.choice(correct_indices, size=9, replace=False)
        plot_predictions_grid(
            images=X_test[selected_correct],
            true_labels=y_test[selected_correct],
            pred_labels=pred_labels[selected_correct],
            confidence_scores=confidences[selected_correct],
            grid_title="Correct Test Set Predictions",
            save_path=os.path.join(results_dir, "predictions_correct.png")
        )
        
    # 5. Create a grid of incorrect predictions
    wrong_indices = np.where(pred_labels != y_test)[0]
    if len(wrong_indices) >= 9:
        selected_wrong = np.random.choice(wrong_indices, size=9, replace=False)
        plot_predictions_grid(
            images=X_test[selected_wrong],
            true_labels=y_test[selected_wrong],
            pred_labels=pred_labels[selected_wrong],
            confidence_scores=confidences[selected_wrong],
            grid_title="Incorrect Test Set Predictions",
            save_path=os.path.join(results_dir, "predictions_incorrect.png")
        )
    else:
        print(f"Only {len(wrong_indices)} misclassified samples found. Cannot plot 9-grid of errors.")


def main() -> None:
    """Parses command line arguments and runs selected workflow modes."""
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and test a Feedforward Neural Network on MNIST from scratch."
    )
    parser.add_argument(
        "--mode", 
        choices=["train", "evaluate", "predict"], 
        required=True,
        help="Pipeline mode to execute: 'train' to train model, 'evaluate' to test on test set, 'predict' to plot predictions."
    )
    parser.add_argument(
        "--data_dir", 
        default="data", 
        help="Directory where MNIST dataset is downloaded and cached."
    )
    parser.add_argument(
        "--model_dir", 
        default="models/best_model", 
        help="Directory where the trained model parameters are saved/loaded."
    )
    parser.add_argument(
        "--results_dir", 
        default="results", 
        help="Directory where metric plots and visualization outputs are saved."
    )
    
    # Optional hyperparameter configuration overrides
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate for optimization.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=64, help="Size of mini-batches.")
    parser.add_argument(
        "--optimizer", 
        choices=["sgd", "momentum", "adam"], 
        default="adam", 
        help="Optimization algorithm."
    )
    parser.add_argument(
        "--init", 
        choices=["random", "xavier", "he"], 
        default="he", 
        help="Layer parameter initialization method."
    )
    parser.add_argument(
        "--loss", 
        choices=["cce", "mse"], 
        default="cce", 
        help="Loss function to optimize."
    )
    
    args = parser.parse_args()
    
    # Setup Network Configuration
    config = NetworkConfig(
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        initialization=args.init,
        loss_function=args.loss
    )
    
    if args.mode == "train":
        run_training(config, args.data_dir, args.model_dir, args.results_dir)
    elif args.mode == "evaluate":
        run_evaluation(args.model_dir, args.data_dir, args.results_dir)
    elif args.mode == "predict":
        run_prediction_demos(args.model_dir, args.data_dir, args.results_dir)


if __name__ == "__main__":
    main()
