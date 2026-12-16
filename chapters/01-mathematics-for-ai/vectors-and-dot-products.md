[Back to chapter](README.md) | [Back to book](../../README.md)

# 1.1 Vectors and dot products

Represent a ticket by counts of refund and crash terms. A dot product multiplies each count by its corresponding weight and sums the results.

That single operation, multiply matching entries and add, sits inside almost every model in this book: linear classifiers, neural network layers, attention heads and vector search all compute dot products millions of times per second. This lesson builds the intuition you need to read those formulas later.

## Learning objectives

After this lesson you can:

- turn a support ticket into a feature vector and say what each position means;
- compute a dot product by hand and in Python;
- explain why the dot product rewards both alignment and magnitude;
- normalize vectors and compute cosine similarity, including the empty-ticket edge case.

## From tickets to vectors

A **vector** is an ordered list of numbers. The order is part of the meaning: position 0 might count refund words and position 1 might count crash words. Every vector in the same space must use the same order, which is why a feature schema such as `["refund_terms", "crash_terms"]` should live in code next to the model rather than in someone's memory.

Consider the ticket from the book's opening:

> “I was charged twice and the app keeps crashing. I want a refund.”

Using a tiny vocabulary of billing terms (`charged`, `refund`) and crash terms (`crash`, `crashing`, `freeze`), we count:

| Position | Feature | Count |
|---|---|---|
| 0 | billing terms | 2 |
| 1 | crash terms | 1 |

The ticket becomes **x = (2, 1)**. Real systems use thousands of positions, one per word, subword or learned dimension, but every idea in this lesson carries over unchanged.

## The dot product

Each queue has a weight vector describing how much each feature argues for that queue. The billing queue might use **w = (3, −1)**: billing terms push the score up and crash terms push it down. The dot product is

```
x · w = x₀w₀ + x₁w₁ + … + xₙ₋₁wₙ₋₁
```

Read it as a weighted vote. Each feature contributes `count × weight`, and contributions add independently. A negative weight is evidence against the queue, and a zero weight means the feature is ignored.

### Geometric view

The dot product also equals

```
x · w = ‖x‖ ‖w‖ cos θ
```

where `‖x‖ = √(x₀² + x₁² + …)` is the vector's length and θ is the angle between the vectors. This tells you three things at once:

- **Same direction** (θ = 0°, cos θ = 1): the score is as large as the lengths allow.
- **Perpendicular** (θ = 90°, cos θ = 0): the score is zero. The ticket has nothing the queue cares about.
- **Opposite** (θ = 180°, cos θ = −1): the score is as negative as possible.

Because the lengths multiply in, a longer vector produces a larger score even when the direction is unchanged. That is sometimes what you want and sometimes a bug.

## Worked example

A ticket with counts (2, 1) and billing weights (3, −1) scores 5. Repeating the message doubles that score. If repetition should carry little weight, compare unit vectors using cosine similarity and handle empty tickets separately.

Step by step:

1. **Score the ticket.** (2 × 3) + (1 × −1) = 6 − 1 = **5**.
2. **Repeat the message.** A customer who pastes the complaint twice produces (4, 2). The score becomes (4 × 3) + (2 × −1) = 12 − 2 = **10**. Nothing about the issue changed, yet the billing score doubled.
3. **Normalize.** Divide each vector by its length. ‖(2, 1)‖ = √5 ≈ 2.236 and ‖(3, −1)‖ = √10 ≈ 3.162. Cosine similarity is 5 / (2.236 × 3.162) = 5 / √50 ≈ **0.707**.
4. **Check the repeated ticket.** (4, 2) has length √20, so cosine similarity is 10 / (√20 × √10) = 10 / √200 ≈ **0.707**. The same value: cosine similarity only measures direction.
5. **Handle the empty ticket.** A message with no vocabulary terms is (0, 0). Its length is zero, so cosine similarity divides by zero. Decide explicitly what that means. A sensible policy is to return a score of 0 and send the ticket to a fallback queue, rather than letting a `ZeroDivisionError` or `NaN` slip into production.

### Comparing queues

Scoring the same ticket against several queues turns the dot product into a router:

| Queue | Weights (billing, crash) | Dot product with (2, 1) |
|---|---|---|
| Billing | (3, −1) | 5 |
| Technical | (−1, 4) | 2 |
| General | (1, 1) | 3 |

Billing wins, but the ticket also mentions a crash. A single winning score hides that the customer has two problems. Chapter 4 returns to this when we discuss thresholds and multi-label decisions.

## In Python

```python
import math


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    return sum(x * y for x, y in zip(a, b))


def cosine(a, b):
    norm_a = math.sqrt(dot(a, a))
    norm_b = math.sqrt(dot(b, b))
    if norm_a == 0 or norm_b == 0:
        return 0.0  # policy decision: empty tickets match nothing
    return dot(a, b) / (norm_a * norm_b)


ticket = [2, 1]
billing = [3, -1]
print(dot(ticket, billing))                   # 5
print(dot([4, 2], billing))                   # 10
print(round(cosine(ticket, billing), 3))      # 0.707
print(round(cosine([4, 2], billing), 3))      # 0.707
print(cosine([0, 0], billing))                # 0.0
```

Note the length check. Python's `zip` silently stops at the shorter list, so without the check a schema mismatch would produce a wrong number instead of an error. In NumPy the same computation is `a @ b` or `np.dot(a, b)`, which raises on mismatched shapes.

## Common pitfalls

- **Mismatched feature order.** If the training pipeline writes (billing, crash) and the serving pipeline writes (crash, billing), every score is wrong and nothing crashes. Store the schema and assert it at load time.
- **Silent truncation.** `zip` drops trailing features. Always check lengths.
- **Length bias.** Raw dot products favor long tickets and long documents. Decide whether magnitude carries meaning before choosing between dot product and cosine similarity.
- **Zero vectors.** Cosine similarity is undefined for empty inputs. Pick a value and a fallback route deliberately.
- **Uninterpretable units.** Mixing counts with, say, account age in days lets the larger-scale feature dominate. Chapter 2 covers scaling.

## Key takeaways

- A vector is an ordered list of numbers whose positions follow a fixed schema.
- The dot product is a weighted sum: each feature contributes count × weight.
- Geometrically it combines direction (cos θ) with magnitude (the two lengths).
- Cosine similarity removes magnitude, which makes repeated text harmless but requires special handling for empty vectors.

## Check your understanding

1. What changes when you reverse the order of the features in only one vector?
2. Compute the dot product of (1, 3) with (3, −1). What does the sign tell the router?
3. A ticket has vector (0, 5). What is its cosine similarity with (3, −1), rounded to two decimals?
4. When might you *want* the raw dot product rather than cosine similarity?

<details markdown="1">
<summary>Answers</summary>

1. The positions no longer line up, so each count is multiplied by the weight for a different feature. For (2, 1) against (−1, 3) instead of (3, −1), the score becomes −2 + 3 = 1 instead of 5. The code still runs, and that is what makes this bug dangerous.
2. 3 − 3 = 0. The billing evidence and the crash evidence cancel out, so this queue has no net preference.
3. The dot product is −5. The lengths are 5 and √10, so the cosine is −5 / (5 × 3.162) ≈ −0.32. That is mild evidence against billing.
4. When magnitude carries real information, for example when a larger count genuinely means a stronger signal, or when an embedding model was trained so that vector length encodes confidence or importance.

</details>

*Last reviewed: 2026-12-16*

**Next** → [1.2 Conditional probability](conditional-probability.md)
