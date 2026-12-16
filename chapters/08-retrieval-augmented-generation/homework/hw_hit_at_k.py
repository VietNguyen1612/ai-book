"""Retrieval-Augmented Generation exercise."""


def hit_at_k(ranked, relevant, k):
    """Return whether any of the first k IDs appears in relevant. Assume k is nonnegative."""
    raise NotImplementedError


if __name__ == "__main__":
    assert hit_at_k(["a", "b"], ["b"], 1) == False
    assert hit_at_k(["a", "b"], ["b"], 2) == True
    assert hit_at_k(["a"], ["a"], 0) == False
    print("All examples passed.")
