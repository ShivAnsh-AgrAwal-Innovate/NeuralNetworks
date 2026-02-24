import numpy as np
import matplotlib.pyplot as plt

from Model.forward import forward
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
# build confusion matrix
# ------------------
conf_mat = np.zeros((10, 10), dtype=int)

for i in range(len(X_test)):
    x = X_test[i].reshape(1, 784)
    y_true = y_test[i]

    _, _, _, y_hat = forward(x, params)
    y_pred = np.argmax(y_hat)

    conf_mat[y_true, y_pred] += 1

# ------------------
# plot confusion matrix
# ------------------
plt.figure(figsize=(8, 6))
plt.imshow(conf_mat, cmap="Blues")
plt.colorbar()
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("MNIST Confusion Matrix")

for i in range(10):
    for j in range(10):
        plt.text(j, i, conf_mat[i, j],
                 ha="center", va="center", fontsize=8)

# If using GUI, uncomment:
# plt.show()

# If running in WSL / no-GUI:
plt.savefig("confusion_matrix.png")
plt.close()

print("Confusion matrix saved as confusion_matrix.png")