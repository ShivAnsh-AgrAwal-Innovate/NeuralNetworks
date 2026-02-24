"""
PROJECT: MNIST Neural Network from Scratch
ARCHITECTURE: [784] -> [Hidden_Layer] -> [Softmax_Output]

======================================================================
1. FORWARD PROPAGATION
======================================================================
Input Vector (X): Normalized pixels [0, 1]
Hidden Layer (z1): z1 = W1 · X + b1
Activation (a1): a1 = ReLU(z1) = max(0, z1)

Output Layer (z2): z2 = W2 · a1 + b2
Activation (a2): a2 = Softmax(z2)_i = exp(z2_i) / Σ exp(z2_j)
   * Softmax ensures Σ(a2) = 1.0 (Probability Distribution)

======================================================================
2. LOSS FUNCTION (Cross-Entropy)
======================================================================
Loss (L) = -Σ y_true_i * ln(a2_i)
   * Since y_true is One-Hot, L = -ln(a2_correct_class)

======================================================================
3. GRADIENT DERIVATION (The Backpropgation "Magic")
======================================================================
We use the Chain Rule to find how Loss changes w.r.t. Weights.

A. OUTPUT LAYER GRADIENT (dz2):
   ∂L/∂z2 = (∂L/da2) * (da2/dz2)
   * ∂L/da2 = -1/a2 (Derivative of -ln(a))
   * da2/dz2 = a2(1 - a2) (Derivative of Softmax)
   Multiplying them: (-1/a2) * a2(1 - a2) = a2 - 1

   => FINAL dz2 = Prediction - Actual (a2 - y_true)

B. WEIGHTS 2 GRADIENT (dW2):
   ∂L/∂W2 = dz2 · a1^T

C. HIDDEN LAYER GRADIENT (dz1):
   ∂L/∂z1 = (W2^T · dz2) * f'(z1)
   * f'(z1) is the derivative of ReLU: (1 if z1 > 0, else 0)

======================================================================
4. PARAMETER UPDATE (Gradient Descent)
======================================================================
W = W - (Learning_Rate * dW)
b = b - (Learning_Rate * db)

Kudos to Bernoulli and Euler for 'e' - without it, these 
derivatives would not cancel out so cleanly!
======================================================================
"""



