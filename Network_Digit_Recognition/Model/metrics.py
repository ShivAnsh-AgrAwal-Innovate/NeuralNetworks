import numpy as np

def accuracy(y_hat, y_true):
    """
    y_hat: (1,10) softmax output
    y_true: integer label
    """
    pred = np.argmax(y_hat)
    return 1 if pred == y_true else 0
