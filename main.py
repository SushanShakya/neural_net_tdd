from src.mlp import MLP


def main():
    mlp = MLP(3, [3, 4, 4, 1])
    inputs = [1, 2, 3]
    output = mlp.compute(inputs)

    print(output)


if __name__ == "__main__":
    main()
