import numpy as np


def mse(y_pred, y_true):
    # Mean Squared Error (MSE) loss
    #
    # y_pred = model prediction
    # y_true = ground truth / target
    #
    # (y_pred - y_true) ** 2  → squared error
    # np.mean(...)            → average over outputs
    #
    # Returns a single scalar value (the loss)
    return np.mean((y_pred - y_true) ** 2)


def mse_derivative(y_pred, y_true):
    # Derivative of MSE loss with respect to predictions (y_pred)
    #
    # This is dL/dy_pred
    #
    # Used as the STARTING gradient for backpropagation
    # This is where ALL gradients originate
    #
    # Division by y_true.size keeps gradient scale stable
    return 2 * (y_pred - y_true) / y_true.size
