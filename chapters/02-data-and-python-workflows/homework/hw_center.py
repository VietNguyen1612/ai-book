"""Data and Python Workflows exercise."""


def center(train, values):
    """Subtract the training mean from every new value. Assume a nonempty training list."""
    raise NotImplementedError


if __name__ == "__main__":
    assert center([2, 4, 6], [10]) == [6]
    assert center([1, 3], [2, 0]) == [0, -2]
    assert center([2], []) == []
    print("All examples passed.")
