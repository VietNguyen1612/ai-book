"""Evaluation and Experiment Design exercise."""


def review(scores, threshold):
    """Return zero-based indices of scores at or above the threshold in input order."""
    raise NotImplementedError


if __name__ == "__main__":
    assert review([0.1, 0.9, 0.5], 0.5) == [1, 2]
    assert review([], 0) == []
    assert review([0.4], 0.5) == []
    print("All examples passed.")
