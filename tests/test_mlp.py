from unittest import TestCase

from src.mlp import MLP


class TestMLP(TestCase):
    def test_create(self):
        n = 2
        hidden_layers = [3, 4, 4]
        perceptron = MLP(n, hidden_layers)
        self.assertEqual(len(perceptron.layers), 3)

        for i, layer in enumerate(perceptron.layers):
            self.assertEqual(len(layer.neurons), hidden_layers[i])

        parameters = perceptron.parameters()
        expected_parameters = sum(hidden_layers)
        tmp = [n, *hidden_layers]
        for i in range(len(tmp) - 1):
            expected_parameters += tmp[i] * tmp[i + 1]

        self.assertEqual(len(parameters), expected_parameters)

    def test_compute(self):
        perceptron = MLP(2, [3, 4, 4])
        inputs = [1, 2]
        outputs = perceptron.compute(inputs)

        self.assertEqual(len(outputs), 4)
