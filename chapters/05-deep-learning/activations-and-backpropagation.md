[Back to chapter](README.md) | [Back to book](../../README.md)

# 5.2 Activations and backpropagation

Stacked affine layers collapse into one affine transformation. An activation such as ReLU introduces a nonlinear step. Backpropagation combines local derivatives by the chain rule.

## Worked example

For y = ReLU(2x − 1), x = 2 gives y = 3 and derivative 2. At x = 0 the derivative is zero, so this example sends no gradient through the inactive unit.

## Check your understanding

What fraction of a batch activates this unit for inputs −1, 0, 1 and 2?

*Last reviewed: 2026-12-16*

**Next** → [5.3 Training and regularization](training-and-regularization.md)
