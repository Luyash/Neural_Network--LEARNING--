
import zipfile
import numpy as np
from functions import *

# =========================
# LOADING DATA
# =========================

with zipfile.ZipFile(
    "Breast Cancer/breast+cancer+wisconsin+diagnostic.zip", "r"
) as zip_file:
    zip_file.extract("wdbc.data")

data = np.genfromtxt("wdbc.data", delimiter=",", dtype=str)

X = data[:, 2:32].astype(float)
y = np.where(data[:, 1:2] == "M", 1, 0).astype(float)

# =========================
# SHUFFLING AND SPLITTING
# =========================

indices = np.random.permutation(len(X))

X = X[indices]
y = y[indices]

split_index = int(len(X) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

# =========================
# STANDARDIZATION
# =========================

train_mean = X_train.mean(axis=0)
train_sd = X_train.std(axis=0)

# Avoid division by zero
train_sd[train_sd == 0] = 1

X_train_scaled = (X_train - train_mean) / train_sd
X_test_scaled = (X_test - train_mean) / train_sd

# =========================
# INITIALIZING WEIGHTS
# =========================

W1 = np.random.randn(30, 16) * np.sqrt(2 / 30)
b1 = np.zeros(16)

W2 = np.random.randn(16, 8) * np.sqrt(2 / 16)
b2 = np.zeros(8)

W3 = np.random.randn(8, 1) * np.sqrt(1 / 8)
b3 = np.zeros(1)

learning_rate = 0.001
batch_size = 32
epochs = 2000

# =========================
# TRAINING
# =========================

for epoch in range(1, epochs + 1):

    # Shuffle training data every epoch
    indices = np.random.permutation(len(X_train_scaled))

    X_train_scaled = X_train_scaled[indices]
    y_train = y_train[indices]

    epoch_loss = 0

    # MINI-BATCH SGD
    for start in range(0, len(X_train_scaled), batch_size):

        X_batch = X_train_scaled[start:start + batch_size]
        y_batch = y_train[start:start + batch_size]

        m = len(X_batch)

        # =====================
        # FORWARD PROPAGATION
        # =====================

        z1 = X_batch @ W1 + b1
        a1 = relu(z1)

        z2 = a1 @ W2 + b2
        a2 = relu(z2)

        z3 = a2 @ W3 + b3
        predicted = sigmoid(z3)

        # Calculate loss
        loss = BCE(y_batch, predicted)
        epoch_loss += loss * m

        # =====================
        # BACKPROPAGATION
        # =====================

        # Output layer
        dz3 = predicted - y_batch

        dW3 = a2.T @ dz3 / m
        db3 = np.sum(dz3, axis=0) / m

        # Hidden layer 2
        da2 = dz3 @ W3.T
        dz2 = da2 * derivative_reLu(z2)

        dW2 = a1.T @ dz2 / m
        db2 = np.sum(dz2, axis=0) / m

        # Hidden layer 1
        da1 = dz2 @ W2.T
        dz1 = da1 * derivative_reLu(z1)

        dW1 = X_batch.T @ dz1 / m
        db1 = np.sum(dz1, axis=0) / m

        # =====================
        # GRADIENT DESCENT
        # =====================

        W3 -= learning_rate * dW3
        b3 -= learning_rate * db3

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

    # Average loss across entire training dataset
    epoch_loss /= len(X_train_scaled)

    # Display progress
    if epoch % 100 == 0:
        print(f"Epoch {epoch} | Loss: {epoch_loss:.6f}")


# =========================
# TESTING
# =========================

z1 = X_test_scaled @ W1 + b1
a1 = relu(z1)

z2 = a1 @ W2 + b2
a2 = relu(z2)

z3 = a2 @ W3 + b3
predicted = sigmoid(z3)

test_loss = BCE(y_test, predicted)

# Convert probabilities into binary predictions
predicted_classes = (predicted >= 0.5).astype(int)

accuracy = np.mean(predicted_classes == y_test) * 100

print("\n=========================")
print("       TEST RESULTS")
print("=========================")

print(f"Test Loss: {test_loss:.6f}")
print(f"Test Accuracy: {accuracy:.2f}%")
