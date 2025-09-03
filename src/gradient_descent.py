class GradientDescent:
    def __init__(self, mlp, loss_fn=None, runs=1000):
        def default_loss_fn(output, expected_output):
            return sum(map(lambda a: (a[0] - a[1]) ** 2, zip(output, expected_output)))

        self.mlp = mlp
        self.runs = runs
        self.loss_fn = default_loss_fn

    def run(self, inputs, expected_output):
        for _ in range(self.runs):
            output = self.mlp.compute(inputs)
            loss = self.loss_fn(output, expected_output)

            if loss.data < 0.01:
                break

            self.mlp.reset_gradient()

            loss.gradient = 1
            loss.backpropagate_all()

            self.mlp.learn()

    def loss(self, inputs, expected_output):
        output = self.mlp.compute(inputs)
        return self.loss_fn(output, expected_output)
