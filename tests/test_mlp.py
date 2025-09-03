from unittest import TestCase

from src.mlp import MLP


class TestMLP(TestCase):
    def test_create(self):
        hidden_layers = [3, 4, 4]
        perceptron = MLP(2, hidden_layers)
        self.assertEqual(len(perceptron.layers), 3)

        for i, layer in enumerate(perceptron.layers):
            self.assertEqual(len(layer.neurons), hidden_layers[i])

    def test_compute(self):
        perceptron = MLP(2, [3, 4, 4])
        inputs = [1, 2]
        outputs = perceptron.compute(inputs)

        self.assertEqual(len(outputs), 4)
