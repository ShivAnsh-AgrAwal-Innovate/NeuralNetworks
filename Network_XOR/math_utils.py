import numpy as np


def sigmoid(z):
    """
    Sigmoid activation function.

    What it does:
    - Takes any real number (negative or positive)
    - Squashes it into the range (0, 1)

    Why we need it:
    - Introduces non-linearity
    - Prevents values from exploding
    - Makes smooth gradients possible for learning

    Example:
        z = 0   -> 0.5
        z = 5   -> ~0.99
        z = -5  -> ~0.01
    """
    return 1 / (1 + np.exp(-z))

def mean_squared_error(prediction, target):
    """
    Mean Squared Error (MSE) loss.

    What it does:
    - Measures how wrong the prediction is
    - Returns a non-negative number
    - Smaller value = better prediction

    Formula:
        (prediction - target)^2

    Why we square:
    - Removes negative sign
    - Penalizes larger mistakes more
    - Creates a smooth curve for gradients (later)

    Important:
    - This function does NOT change weights
    - It only reports error
    """
    error = prediction - target
    return error ** 2

def mean_squared_error_derivative(prediction, target):
    """
    Derivative of Mean Squared Error (MSE) with respect to prediction.

    What this tells us:
    - If prediction is too big or too small
    - How strongly it is wrong

    Formula:
        d/d(prediction) [(prediction - target)^2]
        = 2 * (prediction - target)

    Interpretation:
    - Positive value  -> prediction is too large
    - Negative value  -> prediction is too small
    - Zero            -> perfect prediction (no correction needed)

    Important:
    - This does NOT change weights
    - It only measures direction and magnitude of error
    """
    return 2 * (prediction - target)

def sigmoid_derivative(output):
    
    return output * (1 - output)

def linear_output_derivative_wrt_weight(input_value):
    """
    Derivative of the linear output with respect to a single weight.

    Why input value is used:
    - Linear output is computed as input * weight + bias
    - Changing the weight only scales the corresponding input

    Formula:
        d(linear_output) / d(weight) = input

    Interpretation:
    - Zero input   -> weight has no effect on output
    - Large input  -> weight strongly affects output
    - Negative input -> weight affects output inversely

    Important:
    - This does NOT involve activation
    - This does NOT involve loss
    """
    return input_value

def linear_output_derivative_wrt_bias():
    """
    Derivative of the linear output with respect to bias.

    Why bias derivative is constant:
    - Linear output is computed as sum(inputs * weights) + bias
    - Bias is added directly without scaling

    Formula:
        d(linear_output) / d(bias) = 1

    Interpretation:
    - Bias always affects the linear output equally
    - Allows shifting the activation curve left or right

    Important:
    - This does NOT involve activation
    - This does NOT involve loss
    """
    return 1

def gradient_descent_update(parameter, parameter_gradient, learning_rate):
    """
    Gradient descent update rule for a single parameter.

    What this function does:
    - Adjusts a parameter in the direction that reduces loss
    - Uses the gradient to decide direction and magnitude

    Formula:
        new_parameter = parameter - learning_rate * parameter_gradient

    Interpretation:
    - Positive gradient  -> parameter is decreased
    - Negative gradient  -> parameter is increased
    - Learning rate controls step size, not direction

    Important:
    - This does NOT compute gradients
    - This does NOT loop or train
    - It performs ONE explicit update step
    """
    return parameter - learning_rate * parameter_gradient
