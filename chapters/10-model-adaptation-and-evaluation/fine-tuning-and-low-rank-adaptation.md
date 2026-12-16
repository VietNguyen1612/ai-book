[Back to chapter](README.md) | [Back to book](../../README.md)

# 10.2 Fine-tuning and low-rank adaptation

Supervised fine-tuning teaches behavior from curated input and output pairs. Low-rank adaptation models a weight update as a product of two smaller trainable matrices.

## Worked example

For a 1,024 by 1,024 weight matrix, a rank-eight update uses 1,024 × 8 + 8 × 1,024 = 16,384 trainable values. The original 1,048,576 weights remain present and frozen.

## Check your understanding

Which examples should stay out of training to test generalization to new customers?

*Last reviewed: 2026-12-16*

**Next** → [10.3 Human and automated evaluation](human-and-automated-evaluation.md)
