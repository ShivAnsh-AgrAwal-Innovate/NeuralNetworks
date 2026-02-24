import numpy as np
from neuron import Neuron


class Layer:
    def __init__(self, no_of_inputs, no_of_neurons):
        # no_of_inputs  = number of values each neuron in this layer will receive
        # no_of_neurons = number of neurons in this layer

        # Create a list of Neuron objects
        # Each neuron has its own weights and bias
        # All neurons receive the SAME input vector
        self.neurons = [Neuron(no_of_inputs) for _ in range(no_of_neurons)]


    def forward(self, inputs):
        # inputs = output array from previous layer
        # shape: (no_of_inputs,)
        self.inputs = inputs

        # outputs will store activations of all neurons in this layer
        outputs = []

        # Forward pass through each neuron
        for neuron in self.neurons:
            # Each neuron computes its own activation
            outputs.append(neuron.forward(inputs))

        # Convert list of activations into numpy array
        # This array becomes input for the next layer
        return np.array(outputs)


    def backward(self, dL_dout):
        # dL_dout = derivative of Loss with respect to this layer's output
        # shape: (no_of_neurons,)
        # Each value corresponds to dL/da for one neuron

        # Initialize gradient w.r.t inputs with zeros
        # Same shape as inputs because we will accumulate blame
        dL_dinputs = np.zeros_like(self.inputs, dtype = float)

        # Backward pass through each neuron
        for i, neuron in enumerate(self.neurons):
            # dL_dout[i] = gradient meant for this specific neuron
            # neuron.backward returns dL/dinputs contributed by this neuron
            dL_dinputs += neuron.backward(dL_dout[i])

        # Return total gradient w.r.t inputs
        # This will be passed to the previous layer
        return dL_dinputs


    def update(self, lr):
        # Update weights and bias for all neurons in this layer
        for neuron in self.neurons:
            neuron.update(lr)
