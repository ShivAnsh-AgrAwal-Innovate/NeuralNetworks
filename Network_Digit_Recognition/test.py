import numpy as np

from Model.forward import forward
from Model.metrics import accuracy
from Data.mnist_loader import load_images, load_labels

# ------------------
# load test data
# ------------------
X_test = load_images("Data/t10k-images-idx3-ubyte")
y_test = load_labels("Data/t10k-labels-idx1-ubyte")

# ------------------
# load trained weights
# ------------------
W1 = np.load("weights/W1.npy")
b1 = np.load("weights/b1.npy")
W2 = np.load("weights/W2.npy")
b2 = np.load("weights/b2.npy")

params = (W1, b1, W2, b2)

# ------------------
# evaluation loop
# ------------------
correct = 0

for i in range(len(X_test)):
    x = X_test[i].reshape(1, 784)
    y_true = y_test[i]

    _, _, _, y_hat = forward(x, params)
    correct += accuracy(y_hat, y_true)

accuracy_pct = (correct / len(X_test)) * 100

print(f"Test Accuracy: {accuracy_pct:.2f}%")
