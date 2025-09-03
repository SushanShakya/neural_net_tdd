from unittest import TestCase
from functools import reduce
from src.gradient_descent import GradientDescent
from src.mlp import MLP
from src.node import Node


class TestGradientDescent(TestCase):
    def test_create(self):
        mlp = MLP(3, [3, 4, 4, 1])
        GradientDescent(mlp, loss_fn=lambda a, b: Node(1))

    def test_parameters(self):
        def loss_fn(output, expected_output):
            return sum(map(lambda a: (a[0] - a[1]) ** 2, zip(output, expected_output)))

        n = 3
        hidden_layers = [3, 4, 4, 1]
        mlp = MLP(n, hidden_layers)
        d = GradientDescent(mlp, loss_fn)
        inputs = [1, 2, 3]
        expected_output = [10]
        parameters = d.parameters(inputs, expected_output)
        expected_parameters = sum(hidden_layers)
        tmp = [n, *hidden_layers]
        for i in range(len(tmp) - 1):
            expected_parameters += tmp[i] * tmp[i + 1]

        self.assertEqual(len(parameters), expected_parameters)
