from unittest import TestCase
from functools import reduce
from src.gradient_descent import GradientDescent
from src.mlp import MLP
from src.node import Node


class TestGradientDescent(TestCase):
    def test_create(self):
        mlp = MLP(3, [3, 4, 4, 1])
        GradientDescent(mlp, loss_fn=lambda a, b: Node(1))
