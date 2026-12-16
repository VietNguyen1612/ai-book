"""Deep Learning exercise."""


def relu(values):
    """Apply the rectified linear activation to a list of numbers."""
    raise NotImplementedError


if __name__ == "__main__":
    assert relu(
        [-1, 0, 2],
    ) == [0, 0, 2]
    assert (
        relu(
            [],
        )
        == []
    )
    assert relu(
        [3, -4],
    ) == [3, 0]
    print("All examples passed.")
