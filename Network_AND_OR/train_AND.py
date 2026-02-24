import numpy as np
from neural_network import neuron_forward
from math_utils import (
    mean_squared_error,
    mean_squared_error_derivative,
    sigmoid_derivative,
    linear_output_derivative_wrt_weight,
    linear_output_derivative_wrt_bias,
    gradient_descent_update
)

# -----------------------------
# Training data (AND problem)
# -----------------------------

training_inputs = [np.array([0.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([1.0, 1.0])]

training_targets = [0.0, 0.0, 0.0, 1.0]

# -----------------------------
# Parameters
# -----------------------------

weights = np.array([0.2, -0.4])
bias = 0.1
learning_rate = 0.1
epochs = 1000000

# -----------------------------
# Training loop
# -----------------------------

for epoch in range(epochs):

    for inputs, target in zip(training_inputs, training_targets):

        prediction = neuron_forward(inputs, weights, bias)
        loss = mean_squared_error(prediction, target)

        loss_grad = mean_squared_error_derivative(prediction, target)
        activation_grad = sigmoid_derivative(prediction)

        d_z_w0 = linear_output_derivative_wrt_weight(inputs[0])
        d_z_w1 = linear_output_derivative_wrt_weight(inputs[1])
        d_z_b = linear_output_derivative_wrt_bias()

        d_loss_w0 = loss_grad * activation_grad * d_z_w0
        d_loss_w1 = loss_grad * activation_grad * d_z_w1
        d_loss_b = loss_grad * activation_grad * d_z_b

        weights[0] = gradient_descent_update(weights[0], d_loss_w0, learning_rate)
        weights[1] = gradient_descent_update(weights[1], d_loss_w1, learning_rate)
        bias = gradient_descent_update(bias, d_loss_b, learning_rate)

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, loss: {loss}")

# -----------------------------
# Final evaluation
# -----------------------------

print("Final predictions:")
for inputs in training_inputs:
    print(inputs, neuron_forward(inputs, weights, bias))
