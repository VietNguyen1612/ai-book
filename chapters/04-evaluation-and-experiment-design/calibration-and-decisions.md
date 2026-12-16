[Back to chapter](README.md) | [Back to book](../../README.md)

# 4.2 Calibration and decisions

A calibrated score of 0.2 means roughly one in five comparable cases is positive. Calibration makes expected costs easier to compare.

A ranking tells you which ticket to review first. A **probability** tells you whether to review it at all. Turning model scores into decisions, such as escalating, asking a human or auto-replying, requires scores you can multiply by costs. This lesson shows how to check whether scores behave like probabilities, how to fix them when they do not, and how to set thresholds from costs instead of by feel.

## Learning objectives

After this lesson you can:

- check calibration with a reliability table and summarize it with the Brier score;
- recalibrate scores with Platt scaling, isotonic regression or temperature scaling;
- derive a cost-based decision threshold;
- combine a cost threshold with a capacity constraint.

## What calibration means

A model is **calibrated** if, among all tickets it scores at about 0.2, about 20% are actually urgent. Calibration is a property of the scores across many cases, not of a single prediction.

Ranking quality and calibration are separate. Multiply every score by 0.5 and the ranking (and any AUC or precision@k) is unchanged, but the probabilities are now wrong by a factor of two. Many training choices, such as class reweighting, oversampling, strong regularization or large neural networks, produce good rankings with poorly calibrated scores.

## Checking calibration

### Reliability table

Group validation tickets into bins by score and compare the mean score with the observed positive rate in each bin:

| Score bin | Tickets | Mean score | Observed urgent rate |
|---|---|---|---|
| 0.0–0.2 | 500 | 0.08 | 0.05 |
| 0.2–0.4 | 200 | 0.29 | 0.18 |
| 0.4–0.6 | 150 | 0.50 | 0.31 |
| 0.6–0.8 | 100 | 0.70 | 0.52 |
| 0.8–1.0 | 50 | 0.89 | 0.80 |

Every bin's observed rate is below its mean score, so this model is **overconfident**: it says 0.7 when the truth is closer to 0.5. Plotted as a chart, a calibrated model lies on the diagonal.

### Summary scores

- The **Brier score** is the mean of (p − y)² over tickets. Lower is better, and it rewards both calibration and sharpness.
- **Expected calibration error (ECE)** is the size-weighted average of |mean score − observed rate| across bins. For the table above, ECE ≈ 0.09. It is easy to explain, but it depends on the binning.

Use at least a few hundred validation examples. With 20 tickets per bin, the observed rates are too noisy to judge.

## Recalibrating

Recalibration learns a mapping from raw score to probability on a **held-out calibration set**, never the training set.

- **Platt scaling** fits a logistic regression on the model's logit: p = σ(a·z + b). Two parameters, good for small data.
- **Temperature scaling** is the special case p = σ(z / T), with one parameter T. It is common for neural networks. T > 1 softens overconfident scores.
- **Isotonic regression** fits any non-decreasing step function. It is flexible and needs more data.

All three preserve the ranking, so precision@k does not change. Only the probabilities move.

## From probabilities to decisions

Suppose reviewing a ticket costs C_review and missing an urgent ticket costs C_miss. If the ticket is urgent with probability p:

```
expected cost of reviewing   = C_review
expected cost of skipping    = p × C_miss
review when p × C_miss > C_review,  i.e.  p > C_review / C_miss
```

The threshold depends only on the cost ratio. That is why calibration matters: the comparison is only meaningful if p is a real probability.

## Worked example

If a review costs 2 units and always prevents a missed incident costing 20, review whenever probability exceeds 0.1. At equality the expected costs match. Scarce review capacity adds a separate ranking constraint.

Step by step:

1. **Threshold.** 2 / 20 = **0.1**.
2. **A ticket at p = 0.15.** Skipping costs 0.15 × 20 = 3 on average, and reviewing costs 2. Review.
3. **A ticket at p = 0.08.** Skipping costs 1.6 and reviewing costs 2. Skip.
4. **At p = 0.10** both cost 2, so either choice is equally good on average.
5. **Capacity.** Suppose 300 tickets per day exceed 0.1 but the team can review only 120. The cost rule says all 300 are worth reviewing. The capacity constraint says only 120 can be. Review the 120 with the highest p, since they have the largest expected savings (p × 20 − 2), and either add reviewers or accept the remaining risk explicitly.

### Using the overconfident model

With the uncalibrated model from the reliability table, a raw score of 0.29 corresponds to an observed rate of about 0.18. Both are above 0.1, so the decision is the same here. But if the costs were 6 and 20 (threshold 0.3), a raw score of 0.35 would trigger a review that the true rate (about 0.2) does not justify. Over many tickets, miscalibration turns into wasted reviews or missed incidents.

## In Python

```python
import math


def reliability(scores, labels, edges=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)):
    rows = []
    for lo, hi in zip(edges, edges[1:]):
        idx = [i for i, s in enumerate(scores) if lo <= s < hi]
        if idx:
            mean_score = sum(scores[i] for i in idx) / len(idx)
            rate = sum(labels[i] for i in idx) / len(idx)
            rows.append((lo, len(idx), round(mean_score, 2), round(rate, 2)))
    return rows


def brier(scores, labels):
    return sum((p - y) ** 2 for p, y in zip(scores, labels)) / len(scores)


def temperature(p, t):
    z = math.log(p / (1 - p))
    return 1 / (1 + math.exp(-z / t))


def should_review(p, review_cost=2, miss_cost=20, prevented=1.0):
    return p * miss_cost * prevented > review_cost


scores = [0.1, 0.15, 0.3, 0.35, 0.7, 0.75, 0.9, 0.95]
labels = [0, 0, 0, 1, 0, 1, 1, 1]
print(reliability(scores, labels))
print(round(brier(scores, labels), 3))
print(round(temperature(0.9, 2.0), 3))  # softened from 0.9 to 0.75
print(should_review(0.15), should_review(0.08))  # True False
```

## Common pitfalls

- **Calibrating on training data.** Training scores are overconfident by construction. Use a separate calibration split.
- **Calibration drift.** When the share of urgent tickets changes (lesson 1.2), calibrated probabilities shift too. Recheck after traffic changes.
- **Bins that are too small.** They make noise look like miscalibration.
- **Thresholds chosen “because 0.5”.** 0.5 is only optimal when the two errors cost the same.
- **Ignoring capacity.** A cost-optimal threshold that produces more flags than people can handle is not a real policy.

## Key takeaways

- Calibration means scores match observed frequencies. It is separate from ranking quality.
- Check calibration with a reliability table and the Brier score on held-out data.
- Platt, temperature and isotonic recalibration fix probabilities without changing the ranking.
- The cost-optimal threshold is C_review / C_miss. Capacity limits then decide how many of those tickets you can act on.

## Check your understanding

1. How does the threshold change if review prevents only half the incidents?
2. A model's scores are all multiplied by 0.8. What happens to its precision@50 and to its Brier score?
3. Why fit temperature scaling on a calibration set instead of the training set?
4. The cost of a missed urgent ticket doubles after a contract change. What happens to the threshold and to the review load?

<details markdown="1">
<summary>Answers</summary>

1. The expected saving from reviewing becomes p × 20 × 0.5 = 10p. Review when 10p > 2, so p > **0.2**. Less effective reviews justify fewer of them.
2. Precision@50 is unchanged because the ranking is identical. The Brier score changes, usually for the worse if the model was calibrated before.
3. The model has fitted its training data and is more confident there than on new data. A temperature fitted on training scores would be too close to 1 and would not correct the overconfidence seen on new tickets.
4. The threshold halves (from 0.1 to 0.05), so more tickets qualify for review. If capacity is fixed, the extra tickets compete for the same slots, which is a strong argument for more reviewers.

</details>

*Last reviewed: 2026-12-16*

**Next** → [4.3 Validation and uncertainty](validation-and-uncertainty.md)
