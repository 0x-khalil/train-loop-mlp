import numpy as np

class SGD:
    def __init__(self, params, lr=0.01):
        self.params = params
        self.lr = lr

    def step(self, grads):
        for i in range(len(self.params)):
            self.params[i] -= self.lr * grads[i]

class RMSprop:
    def __init__(self, params, lr=0.001, rho=0.9, epsilon=1e-8):
        self.params = params
        self.lr = lr
        self.rho = rho
        self.epsilon = epsilon
        # Running average of squared gradients
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        for i in range(len(self.params)):
            # Update moving average of squared gradients
            self.v[i] = self.rho * self.v[i] + (1 - self.rho) * (grads[i]**2)
            # Update parameters
            self.params[i] -= self.lr * grads[i] / (np.sqrt(self.v[i]) + self.epsilon)
