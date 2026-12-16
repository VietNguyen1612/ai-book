[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 3 lab — Classical Machine Learning

This lab has a short Python exercise, a model-comparison problem and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `accuracy(actual, predicted)` in [hw_accuracy.py](hw_accuracy.py). Return the fraction of equal labels for aligned nonempty lists.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/03-classical-machine-learning/homework/hw_accuracy.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- Labels can be any comparable values: integers, strings or booleans.
- The result is a float between 0 and 1.
- The function does not assume a particular positive class.

### Hints

<details markdown="1">
<summary>Hint</summary>

`sum(a == p for a, p in zip(actual, predicted))` counts matches, because `True` adds as 1.

</details>

### Stretch goals

1. Raise `ValueError` if the lists have different lengths or are empty.
2. Write `confusion(actual, predicted, positive)` returning a dict with `tp`, `fp`, `fn` and `tn`.
3. Using your `confusion`, show with a concrete example that a model with *lower* accuracy can have *higher* recall on the urgent class.

## Model-comparison problem

Three approaches are scored on the same 200 held-out tickets (20 urgent):

| Approach | Urgent caught | Routine escalated |
|---|---|---|
| Keyword rule | 14 | 20 |
| Logistic regression | 16 | 12 |
| Gradient boosting | 17 | 15 |

1. Compute the accuracy of each approach.
2. If a missed urgent ticket costs 10 units and an unnecessary escalation costs 1, which approach has the lowest total cost?
3. Logistic regression and boosting differ by one caught ticket. Is that difference convincing on its own? What would you check?
4. A logistic weight for the word “outage” is 1.39. By roughly what factor does that word multiply the odds of urgency?

<details markdown="1">
<summary>Answers</summary>

1. Rule: (14 + 160) / 200 = 87%. Logistic: (16 + 168) / 200 = 92%. Boosting: (17 + 165) / 200 = 91%.
2. Rule: 6 × 10 + 20 = 80. Logistic: 4 × 10 + 12 = 52. Boosting: 3 × 10 + 15 = **45**. Boosting is cheapest, although it has lower accuracy than logistic regression.
3. No. With 20 urgent tickets, one ticket is 5 percentage points of recall and well within noise. Look at paired disagreements and a confidence interval (lesson 4.3), and weigh the extra complexity of boosting.
4. e^1.39 ≈ **4**.

</details>

## Design exercise

Decide whether a learned routing model earns its extra complexity. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **The bar.** Which baseline the model must beat, on which metric, and by how much.
2. **Costs.** Engineering, latency, monitoring and explainability costs of the model compared with the rule.
3. **Evidence.** A concrete ticket the model gets right and the rule gets wrong, and the reverse.
4. **Failure case.** A situation where the model would quietly degrade but the rule would not, such as a new product, a vocabulary shift or a marketing campaign.
5. **Decision.** Ship, don't ship, or ship as an assistant to the rule, with one sentence of justification.

**Next** → [4.1 Precision and recall](../../04-evaluation-and-experiment-design/precision-and-recall.md)
