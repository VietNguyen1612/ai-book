"""Model Adaptation and Evaluation exercise."""


def adapter_size(inputs, outputs, rank):
    """Count trainable values in two low-rank factors without biases."""
    raise NotImplementedError


if __name__ == "__main__":
    assert adapter_size(1024, 1024, 8) == 16384
    assert adapter_size(3, 5, 2) == 16
    assert adapter_size(8, 2, 1) == 10
    print("All examples passed.")
