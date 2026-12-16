"""Classical Machine Learning exercise."""


def accuracy(actual, predicted):
    """Return the fraction of equal labels for aligned nonempty lists."""
    raise NotImplementedError


if __name__ == "__main__":
    assert accuracy([1, 0], [0, 0]) == 0.5
    assert accuracy([1], [1]) == 1
    assert accuracy([0], [1]) == 0
    print("All examples passed.")
