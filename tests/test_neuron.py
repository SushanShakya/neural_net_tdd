from unittest import TestCase

from src.neuron import Neuron
from src.node import Node


class TestNeuron(TestCase):
    def test_create(self):
        l = Neuron(2)
        self.assertEqual(len(l.weights), 2)

    def test_weights_have_random_value_from_0_to_1(self):
        l = Neuron(3)

        for node in l.weights:
            print(node)
            self.assertGreaterEqual(node.data, 0)
            self.assertLessEqual(node.data, 1)

    def test_parameters(self):
        l = Neuron(3)
        parameters = l.parameters()
        self.assertEqual(len(parameters), 4)


class TestNeuronComputation(TestCase):
    def test_compute_with_list_of_literals(self):
        inputs = [1, 2, 3]
        neuron = Neuron(3)
        output = neuron.compute(inputs)

        self.assertIsInstance(output, Node)

    def test_compute_with_list_of_nodes(self):
        inputs = map(lambda a: Node(a), [1, 2, 3])
        neuron = Neuron(3)
        output = neuron.compute(inputs)

        self.assertIsInstance(output, Node)
