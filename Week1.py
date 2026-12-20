import numpy as np

class NeuralNetwork:

    def __init__(self, input_size, hidden_size, output_size):

        self.w1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))

        self.w2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))

    def display_parameters(self):

        print("Weights between input and hidden layers (w1):")
        print(self.w1)

        print("\nWeights between hidden and output layers (w2):")
        print(self.w2)

        print("\nBias of hidden layer (b1):")
        print(self.b1)

        print("\nBias of output layer (b2):")
        print(self.b2)


nn = NeuralNetwork(input_size=2, hidden_size=3, output_size=1)

nn.display_parameters()
