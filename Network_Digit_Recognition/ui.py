import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw

from Model.forward import forward

# ------------------
# load trained weights
# ------------------
W1 = np.load("weights/W1.npy")
b1 = np.load("weights/b1.npy")
W2 = np.load("weights/W2.npy")
b2 = np.load("weights/b2.npy")

params = (W1, b1, W2, b2)

# ------------------
# canvas setup
# ------------------
WIDTH, HEIGHT = 280, 280
BG_COLOR = "black"
DRAW_COLOR = "white"

root = tk.Tk()
root.title("Digit Recognizer (MNIST)")

canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg=BG_COLOR)
canvas.pack()

image = Image.new("L", (WIDTH, HEIGHT), 0)
draw = ImageDraw.Draw(image)

def paint(event):
    x, y = event.x, event.y
    r = 8
    canvas.create_oval(x-r, y-r, x+r, y+r,
                       fill=DRAW_COLOR, outline=DRAW_COLOR)
    draw.ellipse([x-r, y-r, x+r, y+r], fill=255)

canvas.bind("<B1-Motion>", paint)

# ------------------
# prediction
# ------------------
def predict():
    img = image.resize((28, 28))
    arr = np.array(img).astype(np.float32) / 255.0
    x = arr.reshape(1, 784)

    _, _, _, y_hat = forward(x, params)
    pred = np.argmax(y_hat)

    result_label.config(text=f"Prediction: {pred}")

def clear():
    canvas.delete("all")
    draw.rectangle([0, 0, WIDTH, HEIGHT], fill=0)
    result_label.config(text="Prediction: ?")

# ------------------
# buttons
# ------------------
btn_frame = tk.Frame(root)
btn_frame.pack()

tk.Button(btn_frame, text="Predict", command=predict).pack(side=tk.LEFT)
tk.Button(btn_frame, text="Clear", command=clear).pack(side=tk.LEFT)

result_label = tk.Label(root, text="Prediction: ?", font=("Arial", 18))
result_label.pack()

root.mainloop()
