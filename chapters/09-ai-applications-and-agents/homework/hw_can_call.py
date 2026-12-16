"""AI Applications and Agents exercise."""


def can_call(used, limit, remaining, cost):
    """Allow a call only below the call limit and within the remaining budget."""
    raise NotImplementedError


if __name__ == "__main__":
    assert can_call(1, 2, 5, 5) == True
    assert can_call(2, 2, 5, 1) == False
    assert can_call(0, 2, 1, 2) == False
    print("All examples passed.")
