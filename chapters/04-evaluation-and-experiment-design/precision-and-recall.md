[Back to chapter](README.md) | [Back to book](../../README.md)

# 4.1 Precision and recall

Precision asks how many flags were correct. Recall asks how many relevant cases were found. Both depend on the chosen threshold.

[Lesson 1.2](../01-mathematics-for-ai/conditional-probability.md) introduced these two numbers as conditional probabilities. This lesson treats them as the everyday tools for evaluating any system that flags, retrieves or escalates. It covers how to compute them, how they trade off as the threshold moves, and how to choose an operating point that a real team can live with.

## Learning objectives

After this lesson you can:

- compute precision, recall and F1 from a confusion table;
- sweep a threshold and describe the precision–recall trade-off;
- pick an operating point under a fixed review budget using precision@k;
- explain when F1 is and is not a sensible summary.

## Definitions

From the confusion table of a binary flagger:

```
precision = TP / (TP + FP)    “of the flags, how many were right?”
recall    = TP / (TP + FN)    “of the real positives, how many did we flag?”
```

- High precision, low recall means the flags are trustworthy but many urgent tickets go unflagged.
- High recall, low precision means almost nothing slips through but reviewers wade through false alarms.

A **threshold** turns a model's score into a decision: flag if score ≥ t. Lowering t flags more tickets. Recall can only rise or stay the same, and precision usually falls.

## Worked example

A reviewer sees 20 tickets with 15 true positives. Five more urgent tickets were missed. Precision and recall both equal 75%. Adding ten flags that catch all five misses raises recall to 100% and lowers precision to two thirds.

The two operating points:

| | Flags | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| Threshold A | 20 | 15 | 5 | 5 | 15/20 = 0.75 | 15/20 = 0.75 |
| Threshold B | 30 | 20 | 10 | 0 | 20/30 ≈ 0.67 | 20/20 = 1.00 |

Moving from A to B, ten extra reviews found five more urgent tickets, so each extra catch cost two reviews. Whether that is worthwhile depends on what a missed urgent ticket costs and whether the reviewers have the time.

## Sweeping the threshold

Sort tickets by score and imagine lowering the threshold one ticket at a time. Here are ten tickets, of which four are urgent (U) and six routine (R). The two lowest-scoring tickets, both routine, are omitted from the table:

| Rank | Score | Label | Flags | TP | Precision | Recall |
|---|---|---|---|---|---|---|
| 1 | 0.95 | U | 1 | 1 | 1.00 | 0.25 |
| 2 | 0.90 | U | 2 | 2 | 1.00 | 0.50 |
| 3 | 0.80 | R | 3 | 2 | 0.67 | 0.50 |
| 4 | 0.70 | U | 4 | 3 | 0.75 | 0.75 |
| 5 | 0.60 | R | 5 | 3 | 0.60 | 0.75 |
| 6 | 0.40 | R | 6 | 3 | 0.50 | 0.75 |
| 7 | 0.35 | U | 7 | 4 | 0.57 | 1.00 |
| 8 | 0.20 | R | 8 | 4 | 0.50 | 1.00 |

Plotting precision against recall for every cut gives the **precision–recall curve**. Its shape tells you how much precision you must give up for each extra point of recall. Note that precision is not monotonic: it dips at rank 3 and recovers at rank 4.

## Choosing an operating point

### Under a review budget

Teams rarely choose a threshold in the abstract. They have *k* reviews per day. The natural metrics are then:

- **precision@k**, the fraction of the top-k flagged tickets that are urgent;
- **recall@k**, the fraction of all urgent tickets that land in the top k.

If the team can review 4 tickets per batch in the table above, precision@4 = 0.75 and recall@4 = 0.75. Expanding to 7 reviews per batch reaches full recall at precision 0.57.

### Under a recall floor

For safety-critical flags, such as security incidents, set a minimum recall (say 95%) and pick the highest threshold that achieves it on validation data. Then measure the review load it implies, and negotiate if it exceeds capacity.

## F1 and its limits

The **F1 score** is the harmonic mean of precision and recall:

```
F1 = 2PR / (P + R)
```

It is high only when both are high: P = 1.0 and R = 0.1 gives F1 ≈ 0.18. F1 is convenient for comparing models when you have no cost information, but it weights precision and recall equally. If a miss costs ten times a false alarm, F1 optimizes the wrong thing. **Fβ** weights recall β times as much as precision. Better still, use explicit costs (lesson 4.2).

## Multi-class and averaging

With several queues, compute precision and recall per queue. Then:

- **macro-average** takes the unweighted mean across queues, so each queue counts equally and small queues matter;
- **micro-average** pools all decisions, so large queues dominate. For single-label tasks it equals accuracy.

Report per-queue numbers next to any average. A 92% micro-average can hide a security queue at 40% recall.

## In Python

```python
def precision_recall(actual, flagged):
    tp = sum(a and f for a, f in zip(actual, flagged))
    fp = sum(f and not a for a, f in zip(actual, flagged))
    fn = sum(a and not f for a, f in zip(actual, flagged))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def at_k(scores, labels, k):
    ranked = sorted(zip(scores, labels), key=lambda pair: -pair[0])
    top = [label for _, label in ranked[:k]]
    return sum(top) / k, sum(top) / sum(labels)


scores = [0.95, 0.90, 0.80, 0.70, 0.60, 0.40, 0.35, 0.20, 0.10, 0.05]
labels = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0]
for t in (0.75, 0.5, 0.3):
    p, r = precision_recall(labels, [s >= t for s in scores])
    print(t, round(p, 2), round(r, 2))
print(at_k(scores, labels, 4))  # (0.75, 0.75)
```

## Common pitfalls

- **Precision with zero flags.** It is undefined (0/0). Report it as such, or as 0 with a note, rather than as 1.
- **Choosing thresholds on the test set.** Pick the threshold on validation data and confirm on test.
- **Ignoring prevalence shifts.** Precision depends on the share of positives (lesson 1.2). Recall does not. A precision measured in a busy week will not hold in a quiet week.
- **Averaging away the important class.** Always show per-class results for high-stakes queues.

## Key takeaways

- Precision measures trust in flags and recall measures coverage of real positives.
- Lowering the threshold trades precision for recall. The PR curve shows the whole trade-off.
- Under a fixed review budget, precision@k and recall@k describe what the team actually experiences.
- F1 is a convenient summary only when misses and false alarms cost about the same.

## Check your understanding

1. How many reviews per day can the team sustain? Explain why you need that number before choosing a threshold.
2. In the ten-ticket table, which threshold gives the best F1?
3. A model has precision 0.9 and recall 0.3. Another has precision 0.6 and recall 0.6. Which has the higher F1? Which would you deploy for security incidents?
4. Why does micro-averaged recall equal accuracy for single-label multi-class routing?

<details markdown="1">
<summary>Answers</summary>

1. The review capacity fixes k, the number of flags per day the team can act on. The threshold should produce roughly that many flags on typical traffic. Flags beyond capacity are ignored in practice, so they add no recall while eroding trust.
2. At rank 4 (threshold 0.70): P = 0.75 and R = 0.75, so F1 = 0.75. At rank 7: P = 0.57 and R = 1.0, so F1 ≈ 0.73. At rank 2: P = 1.0 and R = 0.5, so F1 ≈ 0.67. Rank 4 is best.
3. F1 = 2 × 0.9 × 0.3 / 1.2 = 0.45 against 0.6, so the second model wins on F1. For security incidents, missing 70% of incidents is unacceptable, so the second (or an even higher-recall setting) is preferable.
4. Each ticket receives exactly one predicted queue. Summed over queues, the true positives are the correct predictions and TP + FN counts every ticket once, so pooled recall = correct / total = accuracy.

</details>

*Last reviewed: 2026-12-16*

**Next** → [4.2 Calibration and decisions](calibration-and-decisions.md)
