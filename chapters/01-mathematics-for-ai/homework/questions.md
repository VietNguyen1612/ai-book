[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 1 lab — Mathematics for AI

This lab has a short Python exercise, a set of pencil-and-paper problems and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `dot_product(a, b)` in [hw_dot_product.py](hw_dot_product.py). Return the dot product of two equal-length numeric lists.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/01-mathematics-for-ai/homework/hw_dot_product.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- Two empty lists return `0`, the identity for addition.
- Orthogonal vectors such as `[1, 0]` and `[0, 1]` return `0`.
- Negative weights reduce the score.
- Floats work as well as integers. Compare floats with `math.isclose` in your own tests rather than `==`.

### Hints

<details markdown="1">
<summary>Hint 1</summary>

Pair matching positions with `zip(a, b)` and multiply each pair.

</details>

<details markdown="1">
<summary>Hint 2</summary>

`sum()` of an empty sequence is `0`, so a one-line generator expression handles the empty case for free.

</details>

### Stretch goals

1. Raise a `ValueError` when the lengths differ, and add a test that checks it with `try`/`except`.
2. Write `norm(a)` and `cosine(a, b)` on top of `dot_product`. Decide what `cosine` returns for an all-zero vector and document the choice in the docstring.
3. Score the ticket `(2, 1)` against the three queues in [lesson 1.1](../vectors-and-dot-products.md) and return the name of the winning queue. What should happen on a tie?

## Pencil-and-paper problems

1. **Dot products.** Compute (1, 2, 0) · (4, −1, 7) and the cosine similarity of (3, 4) with (4, 3).
2. **Conditioning.** A flagger sees 2,000 tickets, of which 50 are urgent. It flags 45 of the urgent tickets and 155 routine ones. Compute recall, precision and the false-positive rate.
3. **Base rates.** Keep that flagger's recall and false-positive rate. What precision would it achieve on a day when 10% of tickets are urgent?
4. **Gradient descent.** For L(w) = (w + 1)², start at w = 3 with η = 0.25 and take three steps. Report w and the loss after each step.

<details markdown="1">
<summary>Answers</summary>

1. 4 − 2 + 0 = **2**. For the cosine, 12 + 12 = 24, and 24 / (5 × 5) = **0.96**.
2. Recall = 45 / 50 = **0.90**. Precision = 45 / 200 = **0.225**. FPR = 155 / 1,950 ≈ **0.079**.
3. 0.9 × 0.1 / (0.9 × 0.1 + 0.0795 × 0.9) ≈ 0.09 / 0.1615 ≈ **0.56**.
4. The derivative is 2(w + 1). w: 3 → 1 → 0 → −0.5. Loss: 16 → 4 → 1 → 0.25.

</details>

## Design exercise

Score a support ticket against a queue and explain what the score means. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Features.** Choose three to five countable features, and say exactly how each is counted (for example, do “refund” and “refunded” both count?).
2. **Weights.** Give weights for two queues and justify each sign.
3. **Interpretation.** What does a score of 0 mean? What does a negative score mean? Is the score a probability? (It is not. Say why.)
4. **Failure case.** Describe a real-sounding ticket your scorer would route wrongly, such as sarcasm, negation (“this is *not* a billing issue”), a second language or a very long pasted log.
5. **Measurement.** Which number from lesson 1.2 would you report to the team lead, and which to the reviewers?

A strong answer names a specific ticket, computes its score and proposes a cheap check that would catch the failure.

**Next** → [2.1 Labels and observation units](../../02-data-and-python-workflows/labels-and-observation-units.md)
