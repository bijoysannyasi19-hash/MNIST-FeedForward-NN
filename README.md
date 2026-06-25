#   MNIST Classification Feedforward Neural Network Built From Scratch

A production-quality, fully modular Feedforward Neural Network (FNN) built **completely from scratch** using only Python and NumPy. No deep learning frameworks (PyTorch, TensorFlow, JAX), automatic differentiation engines (Autograd), or ML model libraries (scikit-learn models) are used. All mathematical formulas, layer propagations, analytical derivatives, optimizers, and evaluation metrics are coded directly using matrix calculus.

---

## 1. Project Overview

The objective is to train a multi-layer neural network to classify handwritten digits (0–9) using the MNIST dataset. The network accepts $28 \times 28$ grayscale images flattened into 784-dimensional input vectors, routes them through configurable hidden layers, and outputs a 10-dimensional probability distribution.

### Core Architecture
- **Input Layer:** 784 neurons (flattened image pixels, normalized).
- **Hidden Layer 1:** 256 neurons with **ReLU** activation.
- **Hidden Layer 2:** 128 neurons with **ReLU** activation.
- **Output Layer:** 10 neurons with **Softmax** activation.
- **Loss Function:** **Categorical Cross-Entropy (CCE)** or **Mean Squared Error (MSE)**.
- **Optimizers:** Mini-batch Gradient Descent, Momentum, and **Adam** (Adaptive Moment Estimation).
- **Early Stopping:** Monitored against validation loss with 10-epoch patience.

---

## 2. Mathematical Foundations

To establish mathematical rigor, we define all equations in terms of matrix operations using the **row-vector convention** for a batch size of $m$ samples.

### 2.1 Forward Propagation
For each layer $l = 1, \dots, L$:
$$Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}$$
$$A^{[l]} = g^{[l]}(Z^{[l]})$$

where:
* $X \in \mathbb{R}^{m \times 784}$ is the input feature matrix, and $A^{[0]} = X$.
* $W^{[l]} \in \mathbb{R}^{n_{l-1} \times n_l}$ is the weight matrix.
* $b^{[l]} \in \mathbb{R}^{1 \times n_l}$ is the bias vector broadcasted to shape $(m, n_l)$.
* $Z^{[l]} \in \mathbb{R}^{m \times n_l}$ is the pre-activation matrix.
* $A^{[l]} \in \mathbb{R}^{m \times n_l}$ is the post-activation matrix.
* $g^{[l]}$ is the activation function of layer $l$.

### 2.2 Activation Functions and Derivatives
* **Sigmoid:**
  $$a = \sigma(z) = \frac{1}{1 + e^{-z}} \implies \frac{d\sigma(z)}{dz} = \sigma(z)(1 - \sigma(z)) = a(1 - a)$$
* **ReLU (Rectified Linear Unit):**
  $$\text{ReLU}(z) = \max(0, z) \implies \frac{d\text{ReLU}(z)}{dz} = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{if } z \le 0 \end{cases}$$
* **Softmax:**
  Normalized probability distribution computed row-wise for batch $m$:
  $$a_i = \text{Softmax}(z)_i = \frac{e^{z_i - \max(z)}}{\sum_j e^{z_j - \max(z)}}$$
  The derivative of Softmax output $a_i$ with respect to logit $z_j$ is a Jacobian matrix $J$:
  $$\frac{\partial a_i}{\partial z_j} = a_i(\delta_{ij} - a_j)$$
  During backward propagation, multiplying the incoming post-activation loss gradient $dA \in \mathbb{R}^{m \times K}$ by the Jacobian yields:
  $$dZ = A \odot \left( dA - \text{row\_sum}(dA \odot A) \right)$$
  *(where $\odot$ represents the Hadamard element-wise product)*.

### 2.3 Loss Functions
* **Categorical Cross-Entropy (CCE):**
  $$L = -\frac{1}{m} \sum_{i=1}^m \sum_{k=1}^K Y_{ik} \log(A^{[L]}_{ik})$$
  $$\frac{\partial L}{\partial A^{[L]}} = -\frac{1}{m} \left( \frac{Y}{A^{[L]}} \right)$$
* **Mean Squared Error (MSE):**
  $$L = \frac{1}{2m} \sum_{i=1}^m \sum_{k=1}^K (A^{[L]}_{ik} - Y_{ik})^2$$
  $$\frac{\partial L}{\partial A^{[L]}} = \frac{1}{m} (A^{[L]} - Y)$$

### 2.4 Backpropagation (Matrix Calculus)
We calculate gradients backwards from output layer $L$ to input layer $1$:
1. **Pre-activation Gradient of Output Layer ($dZ^{[L]}$):**
   * Combined **Softmax + CCE**:
     $$dZ^{[L]} = \frac{1}{m} (A^{[L]} - Y)$$
   * Combined **Softmax + MSE**:
     $$dZ^{[L]} = A^{[L]} \odot \left( dA^{[L]} - \text{row\_sum}(dA^{[L]} \odot A^{[L]}) \right)$$
2. **Hidden Layer Parameter Gradients ($l = L-1, \dots, 1$):**
   * Pre-activation gradient:
     $$dZ^{[l]} = dA^{[l]} \odot {g^{[l]}}'(Z^{[l]})$$
   * Weight gradient matrix:
     $$dW^{[l]} = (A^{[l-1]})^T dZ^{[l]}$$
   * Bias gradient vector:
     $$db^{[l]} = \sum_{i=1}^m dZ^{[l]}_{i, \cdot}$$
   * Input activation gradient (to propagate backwards):
     $$dA^{[l-1]} = dZ^{[l]} (W^{[l]})^T$$

### 2.5 Optimizers
* **Mini-batch Gradient Descent:**
  $$W^{[l]} \leftarrow W^{[l]} - \alpha \cdot dW^{[l]}, \quad b^{[l]} \leftarrow b^{[l]} - \alpha \cdot db^{[l]}$$
* **Momentum:**
  $$v_W^{[l]} \leftarrow \beta \cdot v_W^{[l]} + dW^{[l]} \implies W^{[l]} \leftarrow W^{[l]} - \alpha \cdot v_W^{[l]}$$
* **Adam (Adaptive Moment Estimation):**
  $$m_W^{[l]} \leftarrow \beta_1 m_W^{[l]} + (1 - \beta_1) dW^{[l]}, \quad v_W^{[l]} \leftarrow \beta_2 v_W^{[l]} + (1 - \beta_2) (dW^{[l]})^2$$
  $$\hat{m}_W^{[l]} = \frac{m_W^{[l]}}{1 - \beta_1^t}, \quad \hat{v}_W^{[l]} = \frac{v_W^{[l]}}{1 - \beta_2^t}$$
  $$W^{[l]} \leftarrow W^{[l]} - \frac{\alpha}{\sqrt{\hat{v}_W^{[l]}} + \epsilon} \hat{m}_W^{[l]}$$

---

## 3. Project Structure

```
MNIST-FeedForward-NN/
├── data/                       # Cached MNIST dataset (mnist.npz)
├── models/                     # Best weights/biases (npz) and config (json)
├── results/                    # Validation metrics and evaluation plots
├── notebooks/
│   └── Training.ipynb          # Explanations, interactive run and plotting
├── src/
│   ├── config.py               # Hyperparameters configuration classes
│   ├── data_loader.py          # Disk caching and DataLoader batching
│   ├── preprocessing.py        # Manual normalization and one-hot encoding
│   ├── activation.py           # Sigmoid, ReLU, Softmax and derivatives
│   ├── initialization.py       # He, Xavier, Random weight initialization
│   ├── loss.py                 # Manual CCE and MSE calculations
│   ├── forward.py              # Layer structure and forward cache
│   ├── backward.py             # Analytical layer backprop step
│   ├── optimizer.py            # SGD, Momentum, Adam updates
│   ├── metrics.py              # Classification metrics from scratch
│   ├── visualization.py        # Heatmaps, histories, and prediction grids
│   ├── model.py                # NeuralNetwork wrapper class
│   ├── train.py                # Epoch training loop and early stopping
│   ├── predict.py              # Inference predictor pipeline
│   └── utils.py                # File serialization and seed setting
├── tests/
│   ├── test_activation.py      # Unit tests for activation math
│   ├── test_loss.py            # Unit tests for loss calculations
│   ├── test_forward.py         # Unit tests for layer forward pass
│   └── test_backward.py        # Gradient checking (analytical vs. numerical)
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
├── .gitignore                  # Git tracking exclusions
└── main.py                     # Command-line interface orchestration
```

---

## 4. Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/your-username/MNIST-FeedForward-NN.git
   cd MNIST-FeedForward-NN
   ```

2. **Set up a Virtual Environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 5. Usage Guidelines

The project orchestrates execution via the `main.py` CLI interface.

### 5.1 Training the Model
Train the network with configurable parameters (default uses Adam, He initialization, CCE loss, and hidden layers of `[256, 128]`):
```bash
python main.py --mode train --epochs 50 --lr 0.001 --batch_size 64 --optimizer adam
```
*Outputs are saved under `models/best_model` and convergence curves under `results/training_history.png`.*

### 5.2 Evaluating on the Test Set
Load the best model checkpoint and perform full test evaluation:
```bash
python main.py --mode evaluate
```
*Prints precision, recall, F1, and support for each digit. Heatmap confusion matrix and weight distributions are written to `results/`.*

### 5.3 Plotting Predictions
Generate grids of random, correct, and incorrect predictions:
```bash
python main.py --mode predict
```
*Visual grids are saved to `results/predictions_random.png`, `results/predictions_correct.png`, and `results/predictions_incorrect.png`.*

---

## 6. Verification and Unit Tests

The mathematical formulas are verified using unit tests in the `tests/` directory:
- **Numerical Gradient Checking:** `tests/test_backward.py` perturbs each parameter by $\epsilon = 10^{-5}$ using the finite differences method:
  $$f'(\theta) \approx \frac{f(\theta + \epsilon) - f(\theta - \epsilon)}{2\epsilon}$$
  It asserts that the relative difference between analytical matrix gradients and numerical approximations is $< 10^{-5}$.
- **Forward & Activation checks:** Handcrafted values assert correct pre-activations, thresholds, and derivatives.

Run the entire test suite using `pytest`:
```bash
pytest -v
```

---

## 7. Results

With hyperparameter configurations using the **Adam** optimizer, **He Uniform** initialization, and **CCE** loss, training converges rapidly:
- **Test Accuracy:** achieves **$97.5\%\text{--}98.2\%$** within $15\text{--}30$ epochs.
- **Early Stopping:** triggers when validation loss fails to decrease, preventing overfitting on the training set.

---

## 8. License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
