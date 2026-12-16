"""Inference and MLOps exercise."""


def latency_ms(first_ms, extra_tokens, tokens_per_second):
    """Estimate total milliseconds given a positive generation rate."""
    raise NotImplementedError


if __name__ == "__main__":
    assert latency_ms(250, 200, 40) == 5250
    assert latency_ms(100, 0, 1) == 100
    assert latency_ms(0, 3, 2) == 1500
    print("All examples passed.")
