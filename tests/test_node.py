from unittest import TestCase
from src.node import Node


class TestNode(TestCase):

    def test_create_with_value(self):
        Node(10)

    def test_add(self):
        a = Node(10)
        b = Node(10)
        c = a + b

        self.assertEqual(c.data, 20)
        self.assertEqual(c.op, "+")

    def test_multiply(self):
        a = Node(10)
        b = Node(20)
        c = a * b

        self.assertEqual(c.data, 200)
        self.assertEqual(c.op, "*")

    def test_sub(self):
        a = Node(10)
        b = Node(20)
        c = a - b
        self.assertEqual(c.data, -10)
        self.assertEqual(c.op, "-")

    def test_div(self):
        a = Node(10)
        b = Node(20)
        c = a / b
        self.assertEqual(c.data, 10 / 20)
        self.assertEqual(c.op, "/")

    def test_multiple_variables(self):
        a = Node(10)
        b = Node(20)
        c = Node(30)

        d = a * b + c

        self.assertEqual(d.data, 230)


class TestNodeChildren(TestCase):
    def test_new_node(self):
        n = Node(10)
        self.assertEqual(n.children, ())

    def test_after_add(self):
        a = Node(10)
        b = Node(10)
        c = a + b

        self.assertEqual(c.children, (a, b))

    def test_after_mul(self):
        a = Node(10)
        b = Node(10)
        c = a * b

        self.assertEqual(c.children, (a, b))

    def test_after_sub(self):
        a = Node(10)
        b = Node(10)
        c = a - b

        self.assertEqual(c.children, (a, b))

    def test_after_div(self):
        a = Node(10)
        b = Node(10)
        c = a / b

        self.assertEqual(c.children, (a, b))


class TestNodeGradient(TestCase):
    def test_new_node_gradient_should_be_1(self):
        n = Node(10)
        self.assertEqual(n.gradient, 0)

    def test_after_add(self):
        a = Node(10)
        b = Node(10)
        c = a + b
        c.gradient = 1
        c.backpropagate()
        self.assertEqual(c.gradient, 1)
        self.assertEqual(a.gradient, 1)
        self.assertEqual(b.gradient, 1)

    def test_after_mul(self):
        a = Node(10)
        b = Node(20)
        c = a * b
        c.gradient = 1
        c.backpropagate()
        self.assertEqual(c.gradient, 1)
        self.assertEqual(a.gradient, 20)
        self.assertEqual(b.gradient, 10)

    def test_after_sub(self):
        a = Node(10)
        b = Node(20)
        c = a - b
        c.gradient = 10
        c.backpropagate()
        self.assertEqual(c.gradient, 10)
        self.assertEqual(a.gradient, 10)
        self.assertEqual(b.gradient, 10)

    def test_after_div(self):
        a = Node(10)
        b = Node(20)
        c = a / b
        c.gradient = 1
        c.backpropagate()
        self.assertEqual(c.gradient, 1)
        self.assertEqual(a.gradient, (1 / b.data))
        self.assertEqual(b.gradient, -(a.data / (b.data**2)))


class TestNodeBackpropagate(TestCase):
    def test_after_multiple(self):
        a = Node(10)
        b = Node(20)
        c = Node(5)
        d = a * b
        e = a / c
        f = d + e
        g = f * a
        g.gradient = 1
        g.backpropagate_all()

        self.assertEqual(g.gradient, 1)
        self.assertEqual(f.gradient, a.data)
        self.assertEqual(e.gradient, a.data)
        self.assertEqual(d.gradient, f.gradient)
        self.assertEqual(c.gradient, e.gradient * -(a.data / (c.data**2)))
        self.assertEqual(b.gradient, d.gradient * a.data)
        self.assertEqual(
            a.gradient, (f.data) + (e.gradient * (1 / c.data)) + (d.gradient * b.data)
        )
