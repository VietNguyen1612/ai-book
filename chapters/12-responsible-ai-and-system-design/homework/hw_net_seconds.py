"""Responsible AI and System Design exercise."""


def net_seconds(tickets, saved, corrections, penalty):
    """Compute total time saved in seconds after corrections. All durations are seconds."""
    raise NotImplementedError


if __name__ == "__main__":
    assert net_seconds(500, 30, 25, 240) == 9000
    assert net_seconds(1, 5, 1, 10) == -5
    assert net_seconds(0, 30, 0, 20) == 0
    print("All examples passed.")
