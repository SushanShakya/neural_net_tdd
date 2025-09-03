from src.layer import Layer


class MLP:
    def __init__(self, n, hidden_layers):
        tmp = [n, *hidden_layers]
        self.layers = [Layer(tmp[i], tmp[i + 1]) for i in range(len(tmp) - 1)]

    def compute(self, n):
        inputs = n
        for layer in self.layers:
            output = layer.compute(inputs)
            inputs = output

        return inputs
