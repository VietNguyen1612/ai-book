"""Representation Learning exercise."""


def nearest(points, center):
    """Return the closest number to center from a nonempty list. Keep the first tie."""
    raise NotImplementedError


if __name__ == "__main__":
    assert nearest([1, 2, 9, 12], 10) == 9
    assert nearest([5, 3], 4) == 5
    assert nearest([-8, 0], -7) == -8
    print("All examples passed.")
