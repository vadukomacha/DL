import numpy as np

class NeuralNetwork:

    def __init__(self, input_size, hidden_size, output_size):
        self.w1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))

    def binary_step(self, x):
        return np.where(x >= 0, 1, 0)

    def linear(self, x):
        return x

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def tanh(self, x):
        return np.tanh(x)

    def relu(self, x):
        return np.maximum(0, x)

    def leaky_relu(self, x):
        return np.where(x > 0, x, 0.01 * x)

    def elu(self, x, alpha=1.0):
        return np.where(x > 0, x, alpha * (np.exp(x) - 1))

    def softmax(self, x):
        exp_values = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)


# Create neural network
nn = NeuralNetwork(2, 3, 2)

x = np.array([[-2, -1, 0, 1, 2]])

print("Input:", x)
print("\nBinary step:", nn.binary_step(x))
print("Linear:", nn.linear(x))
print("Sigmoid:", nn.sigmoid(x))
print("Tanh:", nn.tanh(x))
print("ReLU:", nn.relu(x))
print("Leaky ReLU:", nn.leaky_relu(x))
print("ELU:", nn.elu(x))

softmax_input = np.array([[1.0, 2.0, 3.0]])
print("Softmax:", nn.softmax(softmax_input))
