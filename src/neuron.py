from src.node import Node
import random


class Neuron:
    def __init__(self, n):
        self.n = n
        self.bias = Node(random.uniform(0, 1))
        self.weights = [Node(random.uniform(0, 1)) for x in range(n)]

    def parameters(self):
        return [self.bias, *self.weights]

    def compute(self, inputs):
        l1 = self.bias + sum(map(lambda a: a[0] * a[1], zip(inputs, self.weights)))
        return l1.relu()
