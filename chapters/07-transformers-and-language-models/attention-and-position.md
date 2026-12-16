[Back to chapter](README.md) | [Back to book](../../README.md)

# 7.2 Attention and position

Each attention head compares a query with keys, scales the scores and applies softmax to weight the values. A causal mask prevents access to future tokens.

## Worked example

For two allowed scores 0 and ln(3), exponentiation yields 1 and 3. The normalized weights are 0.25 and 0.75. With scalar values 4 and 8, the weighted result is 7. Positional information helps distinguish payment before delivery from delivery before payment.

## Check your understanding

What does the head return if the second token is masked?

*Last reviewed: 2026-12-16*

**Next** → [7.3 Pretraining and decoding](pretraining-and-decoding.md)
