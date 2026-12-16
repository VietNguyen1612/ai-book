"""Mathematics for AI exercise."""


def dot_product(a, b):
    """Return the dot product of two equal-length numeric lists."""
    raise NotImplementedError


if __name__ == "__main__":
    assert dot_product([2, 1], [3, -1]) == 5
    assert dot_product([], []) == 0
    assert dot_product([1, 0], [0, 1]) == 0
    print("All examples passed.")
