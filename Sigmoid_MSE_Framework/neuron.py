import numpy as np

class Neuron:
    def __init__(self, n_inputs):
        # Small random weights
        self.weights = np.random.randn(n_inputs) * 0.01
        self.bias = 0.0

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def forward(self, inputs):
        self.inputs = inputs
        self.z = np.dot(self.weights, inputs) + self.bias
        self.output = self.sigmoid(self.z)   # sigmoid here (hidden layers)
        return self.output

    def backward(self, dL_dout):
        # sigmoid derivative
        da_dz = self.output * (1 - self.output)
        self.delta = dL_dout * da_dz

        self.dW = self.delta * self.inputs
        self.dB = self.delta

        # gradient w.r.t inputs
        return self.delta * self.weights

    def update(self, lr):
        self.weights -= lr * self.dW
        self.bias -= lr * self.dB
