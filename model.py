class MLP:
    def __init__(self, input_size, hidden_sizes, output_size):
        self.layers = [
            DenseLayer(input_size, hidden_sizes[0], 'relu'),
            DenseLayer(hidden_sizes[0], hidden_sizes[1], 'relu'),
            DenseLayer(hidden_sizes[1], hidden_sizes[2], 'relu'),
            DenseLayer(hidden_sizes[2], output_size, 'linear')
        ]

    def softmax(self, x):
        exps = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exps / np.sum(exps, axis=1, keepdims=True)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return self.softmax(x)

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

        # return all weight/bias gradients for the optimizer
        return [(l.dw, l.db) for l in self.layers]

    def get_params(self):
        # return references to weights/biases for the optimizer to update
        params = []
        for l in self.layers:
            params.append(l.weights)
            params.append(l.bias)
        return params
