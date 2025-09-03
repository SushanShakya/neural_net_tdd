from src.neuron import Neuron


class Layer:
    def __init__(self, n, m):
        self.n = n
        self.m = m
        self.neurons = [Neuron(n) for _ in range(m)]

    def parameters(self):
        res = []
        for n in self.neurons:
            res.extend(n.parameters())
        return res

    def compute(self, n):
        return list(map(lambda a: a.compute(n), self.neurons))
