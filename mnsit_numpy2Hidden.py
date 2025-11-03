"""
Implements a neural network using numpy on the MNIST datset. 
Uses 2 hidden layer can pick between sigmoid or ReLU forward pass functions.
Optional plotting to check digit predictions manually.
author: Pietro Paniccia
"""
import numpy as np 
from keras.datasets import mnist 
import matplotlib.pyplot as plt 


PLOT = True
SIGMOID = True
epochs = 25
batch_size = 64
if SIGMOID:
    learning_rate = 0.05
else:
    learning_rate = 0.1

# Load MNIST data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Flatten each 28x28 image to a 784 length vector 
x_train_flat = x_train.reshape(x_train.shape[0], -1)
x_test_flat = x_test.reshape(x_test.shape[0], -1)

x_train_flat = x_train_flat / 255.0
x_test_flat = x_test_flat / 255.0

# One hot encode labels 
num_classes = 10
y_train_encoded = np.eye(num_classes)[y_train]
y_test_encoded = np.eye(num_classes)[y_test]

# Set a random seed for reproducibiility
np.random.seed(42)

input_size = 784
hidden_size = 128
hidden_size2 = 64
output_size = 10

# Random small weights
if SIGMOID:
    W1 = np.random.randn(input_size, hidden_size) * np.sqrt(1/input_size)
    b1 = np.zeros((1,hidden_size))

    W2 = np.random.randn(hidden_size, hidden_size2) * np.sqrt(1/hidden_size2)
    b2 = np.zeros((1, hidden_size2))

    W3 = np.random.randn(hidden_size2, output_size) * np.sqrt(1/hidden_size)
    b3 = np.zeros((1, output_size))
else:
    W1 = np.random.randn(input_size, hidden_size) * 0.01
    b1 = np.zeros((1,hidden_size))

    W2 = np.random.randn(hidden_size, hidden_size2) * 0.01
    b2 = np.zeros((1, hidden_size2))

    W3 = np.random.randn(hidden_size2, output_size) * 0.01
    b3 = np.zeros((1, output_size))

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def softmax(x):
    # Subtract max for numerical stability 
    exp_vals = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

def forward_pass(X, W1, b1, W2, b2, W3, b3):
    # Hidden Layer
    Z1 = np.dot(X, W1) + b1
    if SIGMOID:
        A1 = sigmoid(Z1)
    else:
        A1 = relu(Z1)
    
    # Hidden Layer 2
    Z2 = np.dot(A1, W2) + b2
    if SIGMOID:
        A2 = sigmoid(Z2)
    else:
        A2 = relu(Z2)
    
    # Output Layer 
    Z3 = np.dot(A2, W3) + b3
    A3 = softmax(Z3)
    
    return Z1, A1, Z2, A2, Z3, A3

def compute_loss(y_true, y_pred):
    # avoid log(0) by adding a tiny epsilon 
    m = y_true.shape[0] # batch size
    eps = 1e-9
    log_likelihood = -np.log(y_pred + eps) * y_true
    loss = np.sum(log_likelihood) / m 
    return loss

for epoch in range(epochs):
    # Shuffle dataset each epoch 
    permutation = np.random.permutation(x_train_flat.shape[0])
    x_train_shuffled = x_train_flat[permutation]
    y_train_shuffled = y_train_encoded[permutation]
    
    # Loop over batches 
    for i in range(0, x_train_shuffled.shape[0], batch_size):
        x_batch = x_train_shuffled[i:i+batch_size]
        y_batch = y_train_shuffled[i:i+batch_size]
        
        # Forward pass
        Z1, A1, Z2, A2, Z3, A3 = forward_pass(x_batch, W1, b1, W2, b2, W3, b3)
        
        # Compute Loss
        loss = compute_loss(y_batch, A3)
        
        # Backpropagation
        dZ3 = A3 - y_batch
        m = x_batch.shape[0]
        dW3 = np.dot(A2.T, dZ3) / m
        db3 = np.sum(dZ3, axis=0, keepdims=True) /m
        
        dA2 = np.dot(dZ3, W3.T)
        if SIGMOID:
            dZ2 = dA2 * (A2 * (1 - A2))
        else:
            dZ2 = dA2 * (Z2 > 0)
        
        dW2 = np.dot(A1.T, dZ2) / m # (hidden_size, batch) dot (batch, output_size) -> (hidden_size, output_size)
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        
        dA1 = np.dot(dZ2, W2.T) # (batch, output_size) dot (output_size, hidden_size) -> (batch, hidden_size)
        if SIGMOID:
            dZ1 = dA1 * (A1 * (1 - A1))
        else:
            dZ1 = dA1 * (Z1 > 0) # Element-wise multiply by ReLU derivative
        
        dW1 = np.dot(x_batch.T, dZ1) / m # (input_size, batch) dot (batch, hidden_size) -> (input_size, hidden_size)
        db1 = np.sum(dZ1, axis=0, keepdims=True)
        
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W3 -= learning_rate * dW3 
        b3 -= learning_rate * db3
        
    if PLOT:
        # Pick some test samples
        num_samples = 10
        x_vis = x_test_flat[:num_samples]
        y_vis_true = np.argmax(y_test_encoded[:num_samples], axis=1)

    _, _, _, _, _, A3_test = forward_pass(x_test_flat, W1, b1, W2, b2, W3, b3)
    y_pred = np.argmax(A3_test, axis=1)
    y_true = np.argmax(y_test_encoded, axis=1)
    accuracy = np.mean(y_pred == y_true)
    print(f"Epoch {epoch+1}: Test Accuracy = {accuracy*100:.2f}%")
    
    if PLOT:
        # Plot images with predictions 
        plt.figure(figsize=(12, 3))
        for i in range(num_samples):
            plt.subplot(1, num_samples, i+1)
            plt.imshow(x_vis[i].reshape(28,28), cmap='gray')
            plt.title(f"P:{y_pred[i]}\nT:{y_vis_true[i]}")
            plt.axis('off')
        plt.show()