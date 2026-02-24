import numpy as np

def cross_entropy(y_hat, y_true):
    """
    y_hat: (1,10) softmax probabilities
    y_true: integer label (0-9)
    """
    eps = 1e-9  # avoid log(0)
    return -np.log(y_hat[0, y_true] + eps)
