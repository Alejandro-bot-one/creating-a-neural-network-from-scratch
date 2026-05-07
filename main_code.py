import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time

os.chdir(r"C:\Users\Alejandro\Documents\Proyectos personales\Coding a neural network from scratch")

# ---------------------------- 1. Loading & Generating Data ----------------------------
rng = np.random.default_rng(42)

try:
    data = pd.read_csv("data.csv").to_numpy()
    print("Data loaded from data.csv")
except FileNotFoundError:
    print("data.csv not found. Generating synthetic data (y = x^2)...")
    X_syn = np.linspace(-2, 2, 200).reshape(-1, 1)
    y_syn = (X_syn**2) + rng.normal(0, 0.2, size=(200, 1))
    data = np.hstack((X_syn, y_syn))

n, k = data.shape
k -= 1 

# ---------------------------- 2. Split & Standardize ----------------------------
rng.shuffle(data)
split_idx = int(0.8 * n)

train_data = data[:split_idx]
test_data = data[split_idx:]

X_train = train_data[:, :-1]
y_train = train_data[:, -1].reshape(-1, 1) 

X_test = test_data[:, :-1]
y_test = test_data[:, -1].reshape(-1, 1)

X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train, axis=0)
X_std[X_std == 0] = 1e-8 

X_train = (X_train - X_mean) / X_std
X_test = (X_test - X_mean) / X_std

y_mean = np.mean(y_train)
y_std = np.std(y_train)
if y_std == 0: y_std = 1e-8

y_train = (y_train - y_mean) / y_std
y_test = (y_test - y_mean) / y_std

# ---------------------------- 3. Math Helpers ----------------------------
def init_params(n_inputs, n_hidden, n_outputs):
    W1 = rng.normal(0, 0.1, size=(n_inputs, n_hidden))
    b1 = np.zeros((1, n_hidden))
    W2 = rng.normal(0, 0.1, size=(n_hidden, n_outputs))
    b2 = np.zeros((1, n_outputs))
    return W1, b1, W2, b2

def relu(H):
    return np.maximum(0, H)

def relu_deriv(H):
    return (H > 0).astype(float)

def forward_prop(X, W1, b1, W2, b2):
    H = np.dot(X, W1) + b1
    A = relu(H)
    Y_hat = np.dot(A, W2) + b2
    return H, A, Y_hat

def backward_prop(X, Y, H, A, Y_hat, W2):
    n_samples = X.shape[0]
    dY_hat = (1 / n_samples) * (Y_hat - Y)
    
    dW2 = np.dot(A.T, dY_hat)
    db2 = np.sum(dY_hat, axis=0, keepdims=True)
    
    dA = np.dot(dY_hat, W2.T)
    dH = dA * relu_deriv(H)
    
    dW1 = np.dot(X.T, dH)
    db1 = np.sum(dH, axis=0, keepdims=True)
    
    return dW1, db1, dW2, db2

# ---------------------------- 4. Main Training & Plotting Function ----------------------------
def train_and_visualize(X_train, y_train, X_test, y_test, hidden_neurons, epochs, learning_rate):
    n_inputs = X_train.shape[1]
    n_outputs = y_train.shape[1]
    
    W1, b1, W2, b2 = init_params(n_inputs, hidden_neurons, n_outputs)
    loss_history = []
    
    print("--- Starting Training ---")
    
    for i in range(epochs):
        H, A, Y_hat = forward_prop(X_train, W1, b1, W2, b2)
        
        mse_loss = np.mean((Y_hat - y_train)**2) / 2
        loss_history.append(mse_loss)
        
        dW1, db1, dW2, db2 = backward_prop(X_train, y_train, H, A, Y_hat, W2)
        
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        
        if i % (epochs // 10) == 0 or i == epochs - 1:
            print(f"Epoch {i:5d} | MSE Loss: {mse_loss:.5f}")
            
        time.sleep(0.01)
        
    print("--- Training Completed. Generating plots... ---")
    _, _, y_pred_test = forward_prop(X_test, W1, b1, W2, b2)
    
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(loss_history, color='blue')
    plt.title("Learning Curve (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    k_features = X_train.shape[1]
    
    if k_features == 1:
        plt.scatter(X_test, y_test, color='gray', label='Real Values (Y)', alpha=0.6)
        
        X_line = np.linspace(X_train.min(), X_train.max(), 100).reshape(-1, 1)
        _, _, y_line = forward_prop(X_line, W1, b1, W2, b2)
        
        plt.plot(X_line, y_line, color='red', linewidth=3, label='Network Prediction')
        plt.title("Model Fit: X vs Y")
        plt.xlabel("X (Standardized)")
        plt.ylabel("Y (Standardized)")
    else:
        plt.scatter(y_test, y_pred_test, color='purple', alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Fit')
        plt.title("Real Values vs Predictions")
        plt.xlabel("Real Y (Standardized)")
        plt.ylabel("Predicted Y (Standardized)")

    plt.legend()
    plt.tight_layout()
    plt.show()
    
    return W1, b1, W2, b2, loss_history

# ---------------------------- 5. Execution ----------------------------
NEURONS = 20
EPOCHS = 5000
LR = 0.005

W1_final, b1_final, W2_final, b2_final, losses = train_and_visualize(
    X_train, y_train, X_test, y_test, NEURONS, EPOCHS, LR
)