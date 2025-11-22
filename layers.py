import numpy as np

class DenseLayer:
    def __init__(self, input_dim, output_dim, activation='relu'):
        # ReLU: variance = 2/n
        self.weights = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.bias = np.zeros((1, output_dim))
        self.activation = activation

        # Cache for backprop
        self.input = None
        self.z = None

    def forward(self, x):
        self.input = x
        self.z = np.dot(x, self.weights) + self.bias
        if self.activation == 'relu':
            return np.maximum(0, self.z)
        return self.z # Linear output for the last layer

    def backward(self, dz):
        # Gradient of activation
        if self.activation == 'relu':
            dz[self.z <= 0] = 0

        # Gradients for weights and biases
        self.dw = np.dot(self.input.T, dz)
        self.db = np.sum(dz, axis=0, keepdims=True)

        # Gradient for the previous layer
        return np.dot(dz, self.weights.T)
