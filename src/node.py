class Node:
    def __init__(
        self,
        data,
        children=(),
        op="",
        gradient=0,
        backpropagate=lambda: None,
    ):
        self.data = data
        self.children = children
        self.op = op
        self.gradient = gradient
        self.backpropagate = backpropagate

    def __extract_node(self, n):
        return n if isinstance(n, Node) else Node(n)

    def __neg__(self, n):
        self.data = -self.data
        return self

    def __pow__(self, n):
        out = Node(self.data**n, children=(self, Node(n)), op=f"**{n}")

        def backpropagate():
            self.gradient += out.gradient * (n * (self.data ** (n - 1)))

        out.backpropagate = backpropagate

        return out

    def __add__(self, n):
        v = self.__extract_node(n)
        out = Node(data=self.data + v.data, children=(self, v), op="+")

        def backpropagate():
            self.gradient += out.gradient
            v.gradient += out.gradient

        out.backpropagate = backpropagate

        return out

    def __radd__(self, a):
        return self.__add__(a)

    def __sub__(self, n):
        v = self.__extract_node(n)
        out = Node(data=self.data - v.data, children=(self, v), op="-")

        def backpropagate():
            self.gradient += out.gradient
            v.gradient += out.gradient

        out.backpropagate = backpropagate
        return out

    def __rsub__(self, a):
        return self.__sub__(a)

    def __mul__(self, n):
        v = self.__extract_node(n)
        out = Node(data=self.data * v.data, children=(self, v), op="*")

        def backpropagate():
            self.gradient += out.gradient * v.data
            v.gradient += out.gradient * self.data

        out.backpropagate = backpropagate

        return out

    def __rmul__(self, a):
        return self.__mul__(a)

    def __truediv__(self, n):
        v = self.__extract_node(n)
        out = Node(data=self.data / v.data, children=(self, v), op="/")

        def backpropagate():
            self.gradient += out.gradient * (1 / v.data)
            v.gradient += out.gradient * -(self.data / (v.data**2))

        out.backpropagate = backpropagate

        return out

    def backpropagate_all(self):
        self.backpropagate()

        for child in self.children:
            child.backpropagate_all()

    def reset_gradient(self):
        self.gradient = 0

    def relu(self):
        if self.data < 0:
            self.data = 0
        return self

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"Node({self.data})"
