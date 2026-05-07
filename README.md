#  Neural Network From Scratch (Regression)

An educational and lightweight Neural Network built entirely from scratch in Python using only **NumPy**. 

This project bypasses modern deep learning frameworks (like PyTorch or TensorFlow) to build a foundational understanding of how neural networks actually learn. It implements forward propagation, rigorous matrix-calculus backpropagation, and gradient descent for a supervised regression task.

## Features

* **Zero Magic:** No deep learning frameworks used. Every weight update and gradient is calculated manually using matrix multiplication.
* **Row-Oriented Math:** Uses the standard Machine Learning convention (Individuals in rows, Features in columns) consistent with PyTorch and Scikit-Learn.
* **Dynamic Architecture:** Easily tweak the number of hidden neurons, epochs, and learning rate.
* **Built-in Visualization:** Automatically plots the Learning Curve (MSE Loss) and the final prediction fit using `matplotlib`.
* **Robust Data Handling:** Automatically standardizes inputs (Z-score) to prevent exploding gradients. If no dataset is provided, it seamlessly falls back to generating synthetic non-linear data ($y = x^2$) for instant testing.

## Architecture

* **Input Layer:** Dynamically sizes to the number of features ($k$) in the dataset.
* **Hidden Layer:** 1 layer with a configurable number of neurons ($m$). Uses the **ReLU** activation function.
* **Output Layer:** 1 neuron (Regression task) with a Linear (Identity) activation function.
* **Loss Function:** Mean Squared Error (MSE).
* **Optimization:** Vanilla Gradient Descent.

## Installation & Usage

### Prerequisites
Make sure you have Python installed along with the following libraries:
```bash
pip install numpy pandas matplotlib
