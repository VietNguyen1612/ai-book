[Back to chapter](README.md) | [Back to book](../../README.md)

# 5.1 Tensors and layers

A batch groups examples along one axis. A dense layer applies the same weight matrix and bias to every row.

## Worked example

Multiplying a 32 by 8 input by an 8 by 4 matrix produces 32 rows of four logits. The layer learns 32 weights and four biases. Doubling batch size doubles output rows while keeping 36 parameters.

## Check your understanding

How many parameters are needed for six queues?

*Last reviewed: 2026-12-16*

**Next** → [5.2 Activations and backpropagation](activations-and-backpropagation.md)
