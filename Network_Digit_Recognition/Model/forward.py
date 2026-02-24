import numpy as np
from Model.activations import relu, softmax

def forward(x, params):
    W1, b1, W2, b2 = params

    z1 = x @ W1 + b1
    a1 = relu(z1)

    z2 = a1 @ W2 + b2
    y_hat = softmax(z2)

    return z1, a1, z2, y_hat
