import numpy as np
from math_utils import (
    sigmoid,
    mean_squared_error,
    mean_squared_error_derivative,
    sigmoid_derivative,
    linear_output_derivative_wrt_weight,
    linear_output_derivative_wrt_bias,
    gradient_descent_update
)


def neuron_forward(inputs, weights, bias):
    """
    Forward pass of a single neuron.

    What happens here:
    1. Inputs are multiplied by their weights
    2. All weighted inputs are summed
    3. Bias is added
    4. Activation function is applied

    This function:
    - DOES NOT learn
    - DOES NOT modify weights
    - ONLY produces an output
    """

    # Step 1: weighted sum (linear combination)
    z = np.dot(inputs, weights) + bias

    # Step 2: non-linear activation
    output = sigmoid(z)

    return output

# -----------------------------
# Manual test (no training yet)
# -----------------------------

# Example input (2 features)
inputs = np.array([1.0, 0.4])

# Initial weights (chosen arbitrarily)
weights = np.array([0.2, -0.4])

# Bias
bias = 0.1

# Ground truth (what we WANT)
target = 1.0

# Forward pass
prediction = neuron_forward(inputs, weights, bias)

# Measure error
loss = mean_squared_error(prediction, target)

print("Prediction:            ", prediction)
print("Target:                ", target)
print("Loss:                  ", loss)

# -----------------------------
# Manual test (loss + derivative)
# -----------------------------

loss_grad = mean_squared_error_derivative(prediction, target)

print("Loss derivative:       ", loss_grad)

# -----------------------------
# Manual test (activation sensitivity)
# -----------------------------

activation_grad = sigmoid_derivative(prediction)

print("Sigmoid derivative:    ", activation_grad)

# -----------------------------
# Manual test (linear output sensitivity)
# -----------------------------

derivative_of_linear_output_wrt_weight_0 = linear_output_derivative_wrt_weight(inputs[0])
derivative_of_linear_output_wrt_weight_1 = linear_output_derivative_wrt_weight(inputs[1])

print("Linear output Derivative (weight 0):      ", derivative_of_linear_output_wrt_weight_0)
print("Linear output Derivative (weight 1):      ", derivative_of_linear_output_wrt_weight_1)

# -----------------------------
# Manual test (full chain rule)
# -----------------------------

derivative_of_loss_wrt_weight_0 = (loss_grad * activation_grad * derivative_of_linear_output_wrt_weight_0)
derivative_of_loss_wrt_weight_1 = (loss_grad * activation_grad * derivative_of_linear_output_wrt_weight_1)

print("Derivative of loss w.r.t weight 0:        ", derivative_of_loss_wrt_weight_0)
print("Derivative of loss w.r.t weight 1:        ", derivative_of_loss_wrt_weight_1)

# -----------------------------
# Manual test (bias sensitivity)
# -----------------------------

derivative_of_linear_output_wrt_bias = linear_output_derivative_wrt_bias()

print("Linear output Derivative (bias):          ", derivative_of_linear_output_wrt_bias)

# -----------------------------
# Manual test (loss w.r.t bias)
# -----------------------------

derivative_of_loss_wrt_bias = (loss_grad * activation_grad * derivative_of_linear_output_wrt_bias)
  
print("Derivative of loss w.r.t bias:            ", derivative_of_loss_wrt_bias)

# -----------------------------
# Manual test (parameter update)
# -----------------------------

learning_rate = 0.1

weights[0] = gradient_descent_update(weights[0], derivative_of_loss_wrt_weight_0, learning_rate)

weights[1] = gradient_descent_update(weights[1], derivative_of_loss_wrt_weight_1, learning_rate)

bias = gradient_descent_update(bias, derivative_of_loss_wrt_bias, learning_rate)

print("Updated weights:", weights)
print("Updated bias:", bias)

