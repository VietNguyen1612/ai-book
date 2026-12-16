"""Transformers and Language Models exercise."""


def remaining(window, prompt, reserve):
    """Compute the nonnegative token budget left for evidence."""
    raise NotImplementedError


if __name__ == "__main__":
    assert remaining(8000, 1200, 800) == 6000
    assert remaining(100, 90, 20) == 0
    assert remaining(100, 0, 0) == 100
    print("All examples passed.")
