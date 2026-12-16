[Back to chapter](README.md) | [Back to book](../../README.md)

# 1.2 Conditional probability

A useful question for a reviewer is how often a flagged ticket really is urgent. Conditioning restricts the denominator to tickets that received the flag.

Most confusion about model quality comes from answering the right question with the wrong denominator. “The system catches 80% of urgent tickets” and “80% of flagged tickets are urgent” sound similar, but they are different conditional probabilities and can be wildly different numbers. This lesson gives you the vocabulary to keep them apart.

## Learning objectives

After this lesson you can:

- read P(A | B) aloud and identify its denominator;
- build a 2 × 2 table from counts and compute the conditional probabilities in it;
- use Bayes' rule to move between P(flag | urgent) and P(urgent | flag);
- explain why a rare class makes even a good detector produce many false alarms.

## Notation

- **P(A)** is the probability that event A happens, for example that a ticket is urgent.
- **P(A, B)** (also written P(A ∩ B)) is the probability that both happen: the ticket is urgent *and* flagged.
- **P(A | B)** is read “the probability of A given B”. It is the fraction of B-cases that are also A-cases:

```
P(A | B) = P(A, B) / P(B)
```

In counts, conditioning means *changing the denominator*. You throw away every case where B did not happen and ask what fraction of the remaining cases have A.

## The confusion table

Everything in this lesson follows from four counts. For an urgency flagger:

| | Flagged | Not flagged | Total |
|---|---|---|---|
| **Urgent** | true positives (TP) | false negatives (FN) | TP + FN |
| **Routine** | false positives (FP) | true negatives (TN) | FP + TN |
| **Total** | TP + FP | FN + TN | N |

Two conditional probabilities matter most, and they use different denominators:

- **P(flag | urgent) = TP / (TP + FN).** Divide along the urgent *row*. This is called **recall** or sensitivity: of the urgent tickets, how many did we catch?
- **P(urgent | flag) = TP / (TP + FP).** Divide down the flagged *column*. This is called **precision**: of the flags, how many were right?

A reviewer working through the flagged queue experiences precision. A customer whose urgent ticket was ignored experiences recall.

## Worked example

Of 100 urgent tickets, 80 were flagged. Another 120 routine tickets were flagged too. The urgent fraction among flags is 80/200 or 40%, even though the system caught 80% of urgent tickets.

Suppose the day had 1,000 tickets in total. Filling the table:

| | Flagged | Not flagged | Total |
|---|---|---|---|
| **Urgent** | 80 | 20 | 100 |
| **Routine** | 120 | 780 | 900 |
| **Total** | 200 | 800 | 1,000 |

- P(flag | urgent) = 80 / 100 = **0.80**. The flagger catches most urgent tickets.
- P(urgent | flag) = 80 / 200 = **0.40**. Most flags are false alarms.
- P(flag | routine) = 120 / 900 ≈ **0.133**. The false-positive rate looks small…
- …but routine tickets outnumber urgent ones 9 to 1, so 13% of a large group (120) is larger than 80% of a small group (80).

That last point is the **base-rate effect**. When positives are rare, even a modest false-positive rate fills the flagged queue with routine tickets.

## Bayes' rule

You often know P(flag | urgent) from a test set but need P(urgent | flag) to plan reviewer workload. Bayes' rule connects them:

```
P(urgent | flag) = P(flag | urgent) × P(urgent) / P(flag)
```

and the denominator expands over both kinds of ticket:

```
P(flag) = P(flag | urgent) P(urgent) + P(flag | routine) P(routine)
```

Plugging in the example: 0.8 × 0.1 / (0.8 × 0.1 + 0.133 × 0.9) = 0.08 / 0.2 = 0.40.

### What happens when the base rate shifts

Keep the flagger's behavior fixed (recall 0.8, false-positive rate 0.133) and change how many tickets are urgent:

| Urgent share | P(urgent \| flag) |
|---|---|
| 1% | ≈ 0.06 |
| 10% | 0.40 |
| 30% | ≈ 0.72 |

The same model looks very different to reviewers depending on the traffic mix. During an outage, when a third of tickets are urgent, flags are mostly right. On a quiet day the queue is mostly noise. Chapter 11 returns to this when monitoring traffic shifts.

## In Python

```python
def rates(tp, fn, fp, tn):
    recall = tp / (tp + fn)
    precision = tp / (tp + fp)
    false_positive_rate = fp / (fp + tn)
    return recall, precision, false_positive_rate


def precision_from_bayes(recall, fpr, base_rate):
    flagged = recall * base_rate + fpr * (1 - base_rate)
    return recall * base_rate / flagged


r, p, f = rates(tp=80, fn=20, fp=120, tn=780)
print(r, p, round(f, 3))                        # 0.8 0.4 0.133
for base in (0.01, 0.10, 0.30):
    print(base, round(precision_from_bayes(r, f, base), 2))
```

## Common pitfalls

- **Swapping the condition.** P(flag | urgent) and P(urgent | flag) are different numbers. Always say which group is in the denominator.
- **Ignoring the base rate.** A detector evaluated on a balanced test set (50% urgent) shows much higher precision than it will achieve on real traffic with 5% urgent tickets.
- **Tiny denominators.** “3 of 4 flagged VIP tickets were urgent” is 75%, but four tickets support almost no conclusion. Report counts alongside percentages.
- **Unclear events.** “Urgent” must have a written definition. If two reviewers would label the same ticket differently, the probabilities describe the labeling process as much as the tickets.

## Key takeaways

- Conditioning on B means restricting attention to the cases where B happened.
- Recall divides by actual positives and precision divides by predicted positives.
- Bayes' rule converts between them using the base rate.
- When positives are rare, false positives can dominate the flagged queue even for a good detector.

## Check your understanding

1. How many false flags could you allow to reach 80% precision with the same 80 correct flags?
2. With 1,000 tickets and 100 urgent, what is P(urgent) before you see any flag? How much does a flag raise it?
3. A vendor reports “95% accuracy” on a test set where 5% of tickets are urgent. Why is that number uninformative on its own?
4. In the example, what is P(urgent | not flagged)? Why might the on-call lead care about it?

<details markdown="1">
<summary>Answers</summary>

1. Precision = 80 / (80 + FP) ≥ 0.8 requires 80 + FP ≤ 100, so at most **20** false flags, down from 120.
2. The prior is 100 / 1,000 = 0.10. After a flag it is 0.40, four times higher. A flag is evidence, but not proof.
3. Predicting “routine” for every ticket already scores 95% accuracy while catching zero urgent tickets. Ask for precision and recall.
4. 20 / 800 = 0.025. One in forty unflagged tickets is urgent. If unflagged tickets wait hours, those 20 customers bear the cost of the misses.

</details>

*Last reviewed: 2026-12-16*

**Next** → [1.3 Gradients and learning rates](gradients-and-learning-rates.md)
