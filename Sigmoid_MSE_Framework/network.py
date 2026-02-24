class Network:
    def __init__(self):
        # layers = ordered list of layers in the network
        # The order matters:
        # forward pass → left to right
        # backward pass → right to left
        self.layers = []


    def add_layer(self, layer):
        # Add a layer (object) to the network
        # The network does NOT care what type the layer is,
        # as long as it has forward, backward, and update methods
        self.layers.append(layer)


    def forward(self, x):
        # x = input data or activations from previous layer
        # This will be overwritten at each step

        # Forward pass through all layers
        for layer in self.layers:
            # Output of current layer becomes input to next layer
            x = layer.forward(x)

        # Final output of the network
        return x


    def backward(self, dL_dout):
        # dL_dout = derivative of Loss with respect to
        # the output of the LAST layer

        # Backward pass through layers in reverse order
        for layer in reversed(self.layers):
            # Each layer returns gradient w.r.t its inputs
            # That gradient becomes dL_dout for the previous layer
            dL_dout = layer.backward(dL_dout)


    def update(self, lr):
        # lr = learning rate
        # Tell every layer to update its neurons
        for layer in self.layers:
            layer.update(lr)
