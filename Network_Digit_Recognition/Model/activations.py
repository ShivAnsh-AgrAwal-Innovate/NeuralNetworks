import numpy as np

def relu(z):
    # element-wise: max(0, z)
    return np.maximum(0, z)

def softmax(z):
    # subtract max per row for numerical stability
    max_vals = np.max(z, axis=1).reshape(-1, 1)
    z_shift = z - max_vals

    exp_z = np.exp(z_shift)

    sums = np.sum(exp_z, axis=1).reshape(-1, 1)
    probs = exp_z / sums

    return probs
