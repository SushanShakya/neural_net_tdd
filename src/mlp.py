from src.layer import Layer
from functools import reduce


class MLP:
    def __init__(self, n, hidden_layers):
        tmp = [n, *hidden_layers]
        self.layers = [Layer(tmp[i], tmp[i + 1]) for i in range(len(tmp) - 1)]

    def parameters(self):
        res = []

        for l in self.layers:
            res.extend(l.parameters())

        return res

    def reset_gradient(self):
        for p in self.parameters():
            p.reset_gradient()

    def learn(self, learning_rate=0.0001):
        for p in self.parameters():
            # p.data += learning_rate * (-1 if p.gradient > 0 else 1)
            p.data += learning_rate * (-p.gradient)

    def compute(self, n):
        inputs = n
        for layer in self.layers:
            output = layer.compute(inputs)
            inputs = output

        return inputs
