import numpy as np

def backward(x, y_true, z1, a1, y_hat, params):
    W1, b1, W2, b2 = params

    # one-hot encode label
    y = np.zeros_like(y_hat)
    y[0, y_true] = 1

    # ---- output layer ----
    dZ2 = y_hat - y                     # (1,10)
    dW2 = a1.T @ dZ2                    # (128,10)
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # ---- hidden layer ----
    dA1 = dZ2 @ W2.T                    # (1,128)
    dZ1 = dA1 * (z1 > 0)                # ReLU derivative
    dW1 = x.T @ dZ1                     # (784,128)
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2
