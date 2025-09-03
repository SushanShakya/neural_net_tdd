from src.gradient_descent import GradientDescent
from src.mlp import MLP


def main():
    mlp = MLP(3, [3, 4, 4, 1])
    inputs = [1, 2, 3]
    expected_output = [10]

    gradient_descent = GradientDescent(mlp)
    gradient_descent.run(inputs, expected_output)

    loss = gradient_descent.loss(inputs, expected_output)
    final_output = mlp.compute(inputs)

    print(f"Loss: {loss.data}")
    print(f"Final Output: {final_output[0].data}")


if __name__ == "__main__":
    main()
