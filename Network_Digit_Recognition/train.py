import numpy as np
import os

from Model.forward import forward
from Model.loss import cross_entropy
from Model.backprop import backward
from Model.metrics import accuracy
from Data.mnist_loader import load_images, load_labels

# ------------------
# hyperparameters
# ------------------
lr = 0.01
epochs = 10  

# ------------------
# MNIST data
# ------------------
X = load_images("Data/train-images-idx3-ubyte")
y = load_labels("Data/train-labels-idx1-ubyte")

# ------------------
# initialize weights
# ------------------
W1 = np.random.randn(784, 128) * 0.01
b1 = np.zeros((1, 128))
W2 = np.random.randn(128, 10) * 0.01
b2 = np.zeros((1, 10))

params = (W1, b1, W2, b2)

# ------------------
# training loop
# ------------------
for epoch in range(epochs):
    total_loss = 0.0
    correct = 0

    for i in range(len(X)):
        x = X[i].reshape(1, 784)
        y_true = y[i]

        # forward
        z1, a1, z2, y_hat = forward(x, params)

        # loss
        loss = cross_entropy(y_hat, y_true)
        total_loss += loss

        # backward
        dW1, db1, dW2, db2 = backward(
            x, y_true, z1, a1, y_hat, params
        )

        # update
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

        # accuracy
        correct += accuracy(y_hat, y_true)

    params = (W1, b1, W2, b2)

    print(
        f"Epoch {epoch+1}, "
        f"Loss: {total_loss/len(X):.4f}, "
        f"Accuracy: {(correct/len(X))*100:.2f}%"
    )

# ------------------
# save weights
# ------------------
os.makedirs("weights", exist_ok=True)

np.save("weights/W1.npy", W1)
np.save("weights/b1.npy", b1)
np.save("weights/W2.npy", W2)
np.save("weights/b2.npy", b2)

print("Weights saved.")
