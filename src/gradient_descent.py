class GradientDescent:
    def __init__(self, mlp, loss_fn, runs=1000):
        self.mlp = mlp
        self.runs = runs
        self.loss_fn = loss_fn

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

    def parameters(self, inputs, expected_output):
        self.run(inputs, expected_output)
        return self.mlp.parameters()
