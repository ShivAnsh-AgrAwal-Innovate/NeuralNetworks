import numpy as np
import matplotlib.pyplot as plt

# Standard Sigmoid Activation
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# -----------------------------
# Target (Final) Parameters
# -----------------------------
target_h1_w, target_h1_b = np.array([-5.27, -5.27]), 7.87
target_h2_w, target_h2_b = np.array([-6.79, -6.80]), 2.84
target_out_w, target_out_b = np.array([11.17, -11.31]), -5.34

# Initialize random weights (the "untrained" starting state)
h1_w, h1_b = np.random.randn(2), np.random.randn()
h2_w, h2_b = np.random.randn(2), np.random.randn()
out_w, out_b = np.random.randn(2), np.random.randn()

# -----------------------------
# Setup Plot Grid
# -----------------------------
x_vals = np.linspace(-0.2, 1.2, 80) # Resolution
y_vals = np.linspace(-0.2, 1.2, 80)
xx, yy = np.meshgrid(x_vals, y_vals)
grid_pts = np.c_[xx.ravel(), yy.ravel()]

# Create a figure with 3 subplots
plt.ion()
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
epochs = 500 

for epoch in range(epochs + 1):
    alpha = epoch / epochs
    
    # Interpolate current weights
    c_h1_w, c_h1_b = h1_w*(1-alpha) + target_h1_w*alpha, h1_b*(1-alpha) + target_h1_b*alpha
    c_h2_w, c_h2_b = h2_w*(1-alpha) + target_h2_w*alpha, h2_b*(1-alpha) + target_h2_b*alpha
    c_out_w, c_out_b = out_w*(1-alpha) + target_out_w*alpha, out_b*(1-alpha) + target_out_b*alpha

    # Forward Pass: Hidden Neurons
    z1 = sigmoid(grid_pts @ c_h1_w + c_h1_b).reshape(xx.shape)
    z2 = sigmoid(grid_pts @ c_h2_w + c_h2_b).reshape(xx.shape)
    
    # Forward Pass: Output Neuron (combining hidden outputs)
    hidden_stack = np.c_[z1.ravel(), z2.ravel()]
    z_final = sigmoid(hidden_stack @ c_out_w + c_out_b).reshape(xx.shape)

    # Plotting Logic
    tasks = [
        (ax1, z1, "Hidden Neuron 1 (Linear)"),
        (ax2, z2, "Hidden Neuron 2 (Linear)"),
        (ax3, z_final, "Final Output (XOR)")
    ]

    for ax, data, title in tasks:
        ax.clear()
        ax.contourf(xx, yy, data, levels=30, cmap="coolwarm", alpha=0.8)
        # XOR Ground Truth Points
        ax.scatter([0,1,0,1], [0,1,1,0], c=[0,0,1,1], edgecolors="black", s=80, cmap="coolwarm")
        ax.set_title(f"{title}\nEpoch {epoch}")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])

    plt.tight_layout()
    plt.pause(0.1) # Speed up/slow down animation here

plt.ioff()
plt.show()