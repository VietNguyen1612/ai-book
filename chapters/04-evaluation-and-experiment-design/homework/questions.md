[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 4 lab — Evaluation and Experiment Design

This lab has a short Python exercise, a threshold-selection problem and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `review(scores, threshold)` in [hw_review.py](hw_review.py). Return zero-based indices of scores at or above the threshold in input order.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/04-evaluation-and-experiment-design/homework/hw_review.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- A score exactly equal to the threshold is included (`>=`).
- Indices come back in input order, not sorted by score.
- An empty list returns an empty list.

### Hints

<details markdown="1">
<summary>Hint</summary>

`enumerate(scores)` yields `(index, score)` pairs, so a list comprehension with a condition does the rest.

</details>

### Stretch goals

1. Write `top_k(scores, k)` that returns the indices of the k highest scores, breaking ties by lower index. This is the capacity-limited version of `review`.
2. Write `precision_at_k(scores, labels, k)` using `top_k`.
3. Write `threshold_for_budget(scores, k)` returning the smallest threshold that flags at most k tickets. What happens with ties at the boundary?

## Threshold-selection problem

On a validation day with 1,000 tickets (50 urgent), the model produces:

| Threshold | Flags | Urgent caught |
|---|---|---|
| 0.8 | 30 | 24 |
| 0.6 | 60 | 36 |
| 0.4 | 110 | 44 |
| 0.2 | 220 | 48 |

1. Compute precision and recall at each threshold.
2. Reviewers can handle 80 tickets per day. Which thresholds are feasible, and which would you choose?
3. A review costs 3 units and a missed urgent ticket costs 40. Ignoring capacity, which threshold minimizes total cost (reviews plus misses)?
4. The model's scores are calibrated. What does the cost rule from lesson 4.2 say the threshold should be? Is it consistent with your answer to question 3?

<details markdown="1">
<summary>Answers</summary>

1. 0.8: P = 0.80, R = 0.48. 0.6: P = 0.60, R = 0.72. 0.4: P = 0.40, R = 0.88. 0.2: P ≈ 0.22, R = 0.96.
2. Only 0.8 and 0.6 stay within 80 flags. Choose **0.6** for much higher recall at the same capacity limit.
3. 0.8: 30 × 3 + 26 × 40 = 1,130. 0.6: 180 + 560 = 740. 0.4: 330 + 240 = **570**. 0.2: 660 + 80 = 740. Threshold 0.4 is cheapest.
4. 3 / 40 = 0.075. The rule says to review every ticket above 7.5%, which is lower than any threshold in the table. It agrees with the direction of question 3 (lower thresholds pay off), and suggests testing even lower thresholds if capacity allowed. The conflict with question 2 is the capacity constraint: the cost-optimal policy needs more reviewers.

</details>

## Design exercise

Select a threshold under a fixed review budget. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Inputs.** Review capacity, the costs of each error type, and where those numbers came from.
2. **Choice.** The threshold, the expected daily flag count and the expected recall, with an uncertainty interval.
3. **A concrete ticket** near the threshold, its score, and what happens to it.
4. **Failure case.** For example, a product outage triples the urgent rate. What happens to flag volume and precision at your fixed threshold? Do you keep the threshold or the flag count fixed?
5. **Monitoring.** Which number you would check weekly to know whether the threshold is still right.

**Next** → [5.1 Tensors and layers](../../05-deep-learning/tensors-and-layers.md)
