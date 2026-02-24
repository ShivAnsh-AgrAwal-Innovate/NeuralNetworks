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
# Training data (XOR problem)
# -----------------------------

training_inputs = [np.array([0.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([1.0, 1.0])]

training_targets = [0.0, 1.0, 1.0, 0.0]

# -----------------------------
# Parameters
# -----------------------------

# Hidden layer (2 neurons)
hidden_weights_1 = np.array([0.1, -0.1])
hidden_bias_1 = 0.0

hidden_weights_2 = np.array([-0.1, 0.1])
hidden_bias_2 = 0.0

# Output neuron
output_weights = np.array([0.1, 0.1])
output_bias = 0.0

learning_rate = 0.1
epochs = 100000

# -----------------------------
# Training loop
# -----------------------------

for epoch in range(epochs):

    for inputs, target in zip(training_inputs, training_targets):

        # -------- Forward pass (hidden layer) --------

        hidden_output_1 = neuron_forward(inputs, hidden_weights_1, hidden_bias_1)
        hidden_output_2 = neuron_forward(inputs, hidden_weights_2, hidden_bias_2)

        hidden_outputs = np.array([hidden_output_1, hidden_output_2])

        # -------- Forward pass (output neuron) --------

        prediction = neuron_forward(hidden_outputs, output_weights, output_bias)
        loss = mean_squared_error(prediction, target)

        # -------- Backprop (output neuron) --------

        loss_grad = mean_squared_error_derivative(prediction, target)
        activation_grad = sigmoid_derivative(prediction) 

        d_z_out_w0 = linear_output_derivative_wrt_weight(hidden_outputs[0])
        d_z_out_w1 = linear_output_derivative_wrt_weight(hidden_outputs[1])
        d_z_out_b = linear_output_derivative_wrt_bias()

        d_loss_out_w0 = loss_grad * activation_grad * d_z_out_w0
        d_loss_out_w1 = loss_grad * activation_grad * d_z_out_w1
        d_loss_out_b = loss_grad * activation_grad * d_z_out_b

        # -------- Backprop (hidden neuron 1) --------

        hidden_1_grad = (loss_grad * activation_grad * output_weights[0] * sigmoid_derivative(hidden_output_1))

        d_z_h1_w0 = linear_output_derivative_wrt_weight(inputs[0])
        d_z_h1_w1 = linear_output_derivative_wrt_weight(inputs[1])
        d_z_h1_b = linear_output_derivative_wrt_bias()

        d_loss_h1_w0 = hidden_1_grad * d_z_h1_w0
        d_loss_h1_w1 = hidden_1_grad * d_z_h1_w1
        d_loss_h1_b = hidden_1_grad * d_z_h1_b

        # -------- Backprop (hidden neuron 2) --------

        hidden_2_grad = (loss_grad * activation_grad * output_weights[1] * sigmoid_derivative(hidden_output_2))

        d_z_h2_w0 = linear_output_derivative_wrt_weight(inputs[0])
        d_z_h2_w1 = linear_output_derivative_wrt_weight(inputs[1])
        d_z_h2_b = linear_output_derivative_wrt_bias()

        d_loss_h2_w0 = hidden_2_grad * d_z_h2_w0
        d_loss_h2_w1 = hidden_2_grad * d_z_h2_w1
        d_loss_h2_b = hidden_2_grad * d_z_h2_b

        # -------- Update output neuron --------

        output_weights[0] = gradient_descent_update(output_weights[0], d_loss_out_w0, learning_rate)

        output_weights[1] = gradient_descent_update(output_weights[1], d_loss_out_w1, learning_rate)

        output_bias = gradient_descent_update(output_bias, d_loss_out_b, learning_rate)

        # -------- Update hidden neuron 1 --------

        hidden_weights_1[0] = gradient_descent_update(hidden_weights_1[0], d_loss_h1_w0, learning_rate)

        hidden_weights_1[1] = gradient_descent_update(hidden_weights_1[1], d_loss_h1_w1, learning_rate)

        hidden_bias_1 = gradient_descent_update(hidden_bias_1, d_loss_h1_b, learning_rate)

        # -------- Update hidden neuron 2 --------

        hidden_weights_2[0] = gradient_descent_update(hidden_weights_2[0], d_loss_h2_w0, learning_rate)

        hidden_weights_2[1] = gradient_descent_update(hidden_weights_2[1], d_loss_h2_w1, learning_rate)

        hidden_bias_2 = gradient_descent_update(hidden_bias_2, d_loss_h2_b, learning_rate)

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, loss: {loss}")

# -----------------------------
# Final evaluation
# -----------------------------

print("Final predictions:")
for inputs in training_inputs:
    print(inputs, neuron_forward(np.array([neuron_forward(inputs, hidden_weights_1, hidden_bias_1), neuron_forward(inputs, hidden_weights_2, hidden_bias_2)]), output_weights, output_bias))

# -----------------------------
# Final learned parameters
# -----------------------------

print("\nFinal learned parameters:")

print("\nHidden neuron 1:")
print("Weights:", hidden_weights_1)
print("Bias:", hidden_bias_1)

print("\nHidden neuron 2:")
print("Weights:", hidden_weights_2)
print("Bias:", hidden_bias_2)

print("\nOutput neuron:")
print("Weights:", output_weights)
print("Bias:", output_bias)
