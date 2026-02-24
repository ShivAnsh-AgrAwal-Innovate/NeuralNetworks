import numpy as np
import matplotlib.pyplot as plt

from Model.forward import forward
from Data.mnist_loader import load_images, load_labels

# ------------------
# load MNIST (train or test)
# ------------------

X = load_images("data/train-images-idx3-ubyte")
y = load_labels("data/train-labels-idx1-ubyte")

# ------------------
# load trained weights
# ------------------

W1 = np.load("weights/W1.npy")
b1 = np.load("weights/b1.npy")
W2 = np.load("weights/W2.npy")
b2 = np.load("weights/b2.npy")

params = (W1, b1, W2, b2)

# ------------------
# pick an image
# ------------------
idx = 0  # change this to see different images

x = X[idx].reshape(1, 784)
y_true = y[idx]

_, _, _, y_hat = forward(x, params)
pred = np.argmax(y_hat)

# ------------------
# show image + prediction
# ------------------
plt.imshow(X[idx].reshape(28, 28), cmap="gray")
plt.title(f"True: {y_true} | Predicted: {pred}")
plt.axis("off")
# If using GUI environment, uncomment this:
# plt.show()

# If running in WSL / no-GUI, use this instead:
plt.savefig("prediction.png")
plt.close()


