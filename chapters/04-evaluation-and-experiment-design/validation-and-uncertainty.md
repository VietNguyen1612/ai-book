[Back to chapter](README.md) | [Back to book](../../README.md)

# 4.3 Validation and uncertainty

Use validation data to choose a model and reserve a final test for the selected design. Compare candidates on matched examples.

Every evaluation number is an estimate from a finite sample. “Router B scores 91% and router A scores 90%” may be a real improvement or the luck of which 100 tickets landed in the test set. This lesson covers how to organize data so that choices stay honest, and how to attach uncertainty to the numbers you report.

## Learning objectives

After this lesson you can:

- explain the separate roles of training, validation and test data;
- use cross-validation with grouping or time ordering;
- estimate a confidence interval with the bootstrap, resampling by customer when tickets are correlated;
- compare two models with paired outcomes rather than two independent scores.

## Three roles for data

| Split | Used for | Touched how often |
|---|---|---|
| Training | Fitting weights and preprocessing | Constantly |
| Validation | Choosing models, features, thresholds and hyperparameters | Many times |
| Test | One final, unbiased estimate of the chosen design | Once, at the end |

Every decision informed by a dataset makes that dataset slightly optimistic for the chosen design. Try 50 configurations and keep the best validation score, and some of that score is luck. The test set exists to measure the winner on data that played no part in picking it. If you peek at test results and go back to tuning, you need a new test set.

## Cross-validation

When data is scarce, a single validation split is noisy. **k-fold cross-validation** splits the training data into k folds, trains k times (each time holding out one fold), and averages the k validation scores. The spread across folds gives a rough sense of variability.

The folds must respect the structure from [Chapter 2](../02-data-and-python-workflows/time-splits-and-leakage.md):

- **Grouped k-fold** keeps all tickets from one customer or incident in the same fold.
- **Time-series (forward-chaining) validation** trains on months 1–3 and validates on month 4, then trains on 1–4 and validates on 5, and so on. It never trains on the future.

## Uncertainty in a single score

For an accuracy p measured on n independent tickets, the standard error is approximately √(p(1 − p)/n). With p = 0.9:

| n | Standard error | Rough 95% interval |
|---|---|---|
| 100 | 0.030 | 0.84–0.96 |
| 1,000 | 0.0095 | 0.88–0.92 |
| 10,000 | 0.003 | 0.894–0.906 |

A one-point difference is invisible at n = 100 and clear at n = 10,000. Small slices, such as a single language or product, often have n in the dozens, so report their counts.

### The bootstrap

The **bootstrap** estimates uncertainty for any metric without a formula:

1. Resample n tickets *with replacement* from the test set.
2. Compute the metric on the resample.
3. Repeat 1,000+ times. The 2.5th and 97.5th percentiles of the results give an approximate 95% interval.

If tickets are correlated, because one customer files many similar tickets, resample **customers** (taking all their tickets) rather than individual tickets. Otherwise the interval is too narrow, because it treats ten near-identical tickets as ten independent pieces of evidence.

## Paired comparison

When two models are scored on the *same* tickets, compare them ticket by ticket. Only the tickets where they **disagree** carry information about which is better.

## Worked example

Two routers each get 90 of 100 cases right. They could fail on identical tickets or on disjoint groups. Resample paired outcomes by customer to estimate uncertainty when tickets from a customer are correlated.

Build the paired table:

| | B correct | B wrong |
|---|---|---|
| **A correct** | 85 | 5 |
| **A wrong** | 5 | 5 |

- Both routers score 90%, and they disagree on 10 tickets, 5 each way. There is no evidence that either is better, but the two models clearly make *different* mistakes. Combining them, or routing the disagreements to a human, might beat both.
- Now suppose instead that the disagreements split 9 to 1 in B's favour (A correct/B wrong = 1, A wrong/B correct = 9). B scores 98% against A's 90%, and nearly all disagreements favour B. That is much stronger evidence than two independent scores would suggest.

**McNemar's test** formalizes this using only the disagreement counts b and c: under “no difference”, each disagreement is a coin flip. With b = 1 and c = 9, the probability of a split at least that lopsided is about 0.02, so the difference is unlikely to be luck.

Then resample by customer: draw customers with replacement, recompute the difference in accuracy on their tickets, and report the interval. If one customer contributed 8 of the 9 favourable disagreements, the interval will widen accordingly, and it should.

## In Python

```python
import random
from math import comb


def mcnemar_p(b, c):
    """Two-sided exact p-value from disagreement counts."""
    n, k = b + c, min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_diff(outcomes_by_customer, rounds=2000, seed=0):
    """outcomes_by_customer: {customer: [(a_correct, b_correct), ...]}"""
    rng = random.Random(seed)
    customers = list(outcomes_by_customer)
    diffs = []
    for _ in range(rounds):
        sample = [rng.choice(customers) for _ in customers]
        pairs = [p for c in sample for p in outcomes_by_customer[c]]
        diffs.append(sum(b - a for a, b in pairs) / len(pairs))
    diffs.sort()
    return diffs[int(0.025 * rounds)], diffs[int(0.975 * rounds)]


print(round(mcnemar_p(5, 5), 2))   # 1.0, no evidence either way
print(round(mcnemar_p(1, 9), 3))   # 0.021

data = {
    "C1": [(1, 1), (0, 1), (0, 1)],
    "C2": [(1, 1), (1, 0)],
    "C3": [(0, 1), (1, 1), (1, 1)],
    "C4": [(1, 1)],
}
print(bootstrap_diff(data))  # interval for accuracy(B) − accuracy(A)
```

## Common pitfalls

- **Test-set reuse.** Every look that changes a decision spends some of the test set's honesty.
- **Comparing unpaired scores.** Two models evaluated on different samples cannot be compared ticket by ticket, and their intervals overlap more than necessary.
- **Ignoring clustering.** Resampling tickets when customers are the real unit gives overconfident intervals.
- **Multiple comparisons.** Test 20 slices and one will look significantly different by chance. Decide on key slices in advance.
- **Reporting only the point estimate.** “91%” without an n or an interval invites over-interpretation.

## Key takeaways

- Validation data is for choosing and test data is for a final, untouched estimate.
- Cross-validation folds must respect groups and time.
- Small samples produce wide intervals. Report n and a confidence interval, and resample at the level of correlated units.
- Paired comparisons focus on disagreements and detect real differences with fewer examples.

## Check your understanding

1. Which paired disagreements would you inspect before choosing a router?
2. Model A scores 88% on 200 tickets. Roughly what is the 95% interval?
3. You tried 40 feature sets and report the best validation score as your expected production accuracy. What is wrong?
4. Why does resampling by customer usually widen the bootstrap interval?

<details markdown="1">
<summary>Answers</summary>

1. The tickets where one router is right and the other is wrong, in both directions. Group them by queue, product or language to see whether one router systematically wins on a slice that matters, such as urgent security tickets, even if overall accuracy is tied.
2. The standard error is √(0.88 × 0.12 / 200) ≈ 0.023, so the interval is roughly 0.88 ± 0.045, about **0.835–0.925**.
3. The maximum of 40 noisy estimates is biased upward, because selection inflated it. Report the chosen design's score on an untouched test set instead.
4. Tickets from the same customer tend to succeed or fail together, so the effective sample size is closer to the number of customers than the number of tickets. Resampling customers reflects that.

</details>

*Last reviewed: 2026-12-16*

**Next** → [Chapter 4 lab](homework/questions.md)
