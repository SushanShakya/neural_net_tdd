from unittest import TestCase

from src.layer import Layer
from src.node import Node


class TestLayer(TestCase):
    def test_layer(self):
        l = Layer(3, 2)

        self.assertEqual(len(l.neurons), 2)
        self.assertEqual(l.neurons[0].n, 3)

    def test_parameters(self):
        l = Layer(3, 2)
        parameters = l.parameters()
        self.assertEqual(len(parameters), 2 * (3 + 1))

    def test_compute_with_literal_input(self):
        l = Layer(3, 2)
        inputs = [1, 2, 3]
        output = l.compute(inputs)

        self.assertEqual(len(output), 2)

    def test_compute_with_nodes_input(self):
        l = Layer(3, 2)
        inputs = map(lambda a: Node(a), [1, 2, 3])
        output = l.compute(inputs)

        self.assertEqual(len(output), 2)
        self.assertIsInstance(output, list)

    def test_single_neuron_layers(self):
        l = Layer(3, 1)
        inputs = [1, 2, 3]
        output = l.compute(inputs)

        self.assertIsInstance(output, list)
