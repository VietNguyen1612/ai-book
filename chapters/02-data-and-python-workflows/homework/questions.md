[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 2 lab — Data and Python Workflows

This lab has a short Python exercise, a dataset audit and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `center(train, values)` in [hw_center.py](hw_center.py). Subtract the training mean from every new value. Assume a nonempty training list.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/02-data-and-python-workflows/homework/hw_center.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- The mean comes from `train` only. `values` must never influence it.
- An empty `values` list returns an empty list.
- The input lists are not modified.
- Negative results are expected for values below the mean.

### Hints

<details markdown="1">
<summary>Hint 1</summary>

Compute `mean = sum(train) / len(train)` once, before looping over `values`.

</details>

<details markdown="1">
<summary>Hint 2</summary>

A list comprehension `[v - mean for v in values]` returns a new list and leaves the input alone.

</details>

### Stretch goals

1. Split the function into `fit_center(train) -> float` and `apply_center(mean, values) -> list`, mirroring the fit/transform pattern in [lesson 2.2](../features-and-preprocessing.md).
2. Add standardization: divide by the training standard deviation, and decide what to do when it is zero.
3. Write a test that fails if `center` accidentally uses `values` when computing the mean. Hint: choose values that would change the mean.

## Dataset audit

You receive this export, one row per message:

| message_id | ticket_id | customer_id | sent_at | text | closing_team | csat |
|---|---|---|---|---|---|---|
| m1 | T1 | C9 | 2026-05-01 09:00 | charged twice | billing | 4 |
| m2 | T1 | C9 | 2026-05-01 09:20 | still waiting | billing | 4 |
| m3 | T2 | C9 | 2026-06-12 14:00 | app crashes | tech | 2 |
| m4 | T3 | C4 | 2026-06-30 08:00 | can't log in | — | — |

Answer the following:

1. How many routing examples does this export contain?
2. Which columns must not be used as features for the router, and why?
3. Which row should be excluded from training, and why?
4. If the training period ends on 2026-06-01, which tickets go to training and which to evaluation? Is customer C9 a problem?

<details markdown="1">
<summary>Answers</summary>

1. Three tickets (T1, T2, T3), not four messages.
2. `closing_team` (that is the label candidate, written after routing) and `csat` (collected after resolution). `message_id` is an identifier with no meaning.
3. T3 is still open, with no closing team, so its label is unknown.
4. T1 goes to training and T2 to evaluation. C9 appears in both, which is acceptable for a temporal split, since repeat customers happen in production. Also report a slice of evaluation tickets from new customers to see how the model handles unseen accounts.

</details>

## Design exercise

Build a dataset that recreates what the router knew at arrival time. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Unit and label.** One sentence each, including how you handle tickets that touch two queues.
2. **Feature list.** At least five features, each with the time its value becomes known.
3. **Split plan.** Dates for train, gap, validation and test, plus any grouping.
4. **Preprocessing artifacts.** What gets fitted, where it is saved and how the serving code loads it.
5. **Failure case.** A specific ticket where your dataset would still mislead the model, for example a product field corrected by an agent after arrival but stored only in its corrected form.

**Next** → [3.1 Rules and baselines](../../03-classical-machine-learning/rules-and-baselines.md)
