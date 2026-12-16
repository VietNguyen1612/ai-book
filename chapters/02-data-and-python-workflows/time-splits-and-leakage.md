[Back to chapter](README.md) | [Back to book](../../README.md)

# 2.3 Time splits and leakage

Simulate deployment by placing later decisions in the test set. Only use features available at the prediction timestamp.

A test set is a rehearsal of deployment. If the rehearsal lets the model see information it will not have in production, such as future tickets, later status updates or a sibling message from the same incident, the test score is a fiction. This lesson is about designing splits that rehearse honestly.

## Learning objectives

After this lesson you can:

- choose between random, grouped and time-based splits;
- define the prediction timestamp and audit features against it;
- recognize common forms of leakage in ticket data;
- build point-in-time features from event logs.

## Three kinds of split

| Split | How | Use when |
|---|---|---|
| Random | Shuffle rows, cut 70/15/15 | Rows are independent and the world does not change over time (rare in production) |
| Grouped | Assign whole groups (tickets, customers) to one side | Rows share a cause and you want to test on unseen groups |
| Temporal | Train on earlier data, test on later data | The model will predict the future from the past, as almost every deployed model does |

The support router is trained on past tickets and used on future ones, so a temporal split is the default. Within it, you often also group by customer or incident so that related tickets do not straddle the boundary.

```
|---------- train ----------|-- gap --|-- validation --|-- test --|
Jan                       Aug        Sep             Oct        Nov
```

The **gap** is a short buffer between training and evaluation periods. It removes tickets whose outcome (the label) was still unresolved when training data was frozen, and it mimics the delay between collecting data and deploying a model.

## What leakage is

**Leakage** is any path by which information unavailable at prediction time reaches the model during training or evaluation. Leaked models look excellent offline and disappoint in production. Common sources in ticket data:

- **Post-decision fields.** Resolution tags, closing team, satisfaction score, number of transfers.
- **Updated snapshots.** Exporting today's version of a ticket row, which includes edits made after arrival, such as a corrected product field.
- **Aggregates over the future.** “Customer's total tickets this year”, computed at export time instead of at arrival.
- **Duplicates across the split.** The same incident reported twice, once in training and once in test.
- **Preprocessing fitted on all data**, as in [lesson 2.2](features-and-preprocessing.md).

## Point-in-time features

The fix is to compute every feature **as of the prediction timestamp**. For the router, that timestamp is the moment the ticket arrived. If the ticket system keeps an event log (`created`, `field_changed`, `assigned`, `closed`), you can replay it:

1. For each ticket, take its `created_at` time.
2. Reconstruct each field from events with timestamps ≤ `created_at`.
3. Compute aggregates such as “tickets from this customer in the past 30 days” using only events strictly before `created_at`.

Many feature stores offer this as a **point-in-time join**. If your source only keeps current values, you may need to start logging snapshots now, so that next quarter's training data is honest.

## Worked example

A resolution tag written on Tuesday can perfectly predict the team that closed a Monday ticket. Replaying the query against a Monday snapshot removes that shortcut. Exclude tickets whose outcomes were still unknown at training time.

Unpacking it:

1. A ticket arrives **Monday 10:00** with the text “double charge on my card”.
2. On **Tuesday** an agent closes it and adds the tag `billing/duplicate-charge`.
3. An export on **Wednesday** contains the text, the tag and the closing team. A model trained on this export learns that `billing/*` tags predict the billing team. Validation accuracy approaches 100%.
4. In production on a new Monday, the tag does not exist yet. The model falls back to whatever it learned from text, which it barely used during training, and accuracy drops sharply.
5. **Fix.** Rebuild features from the Monday 10:00 snapshot, so that only the text and the arrival-time fields remain. Accuracy falls to an honest number.
6. **Unresolved outcomes.** Tickets still open when you froze the data have no final label. Including them with a provisional label (such as the current assignee) biases the data toward easy, quickly closed tickets. Exclude them and leave a gap before the test period.

### A quick leakage audit

For every feature, ask: *at what time does this value become known?* Put the answers in a table and reject anything later than the prediction time.

| Feature | Known at | Keep? |
|---|---|---|
| Ticket text | arrival | yes |
| Product field | arrival (if from snapshot) | yes |
| Customer's prior ticket count | arrival (if computed point-in-time) | yes |
| Resolution tag | closing | **no** |
| Number of agent replies | after arrival | **no** |

A second check is empirical. Train a model on each feature alone. Any single feature with suspiciously high accuracy deserves investigation.

## In Python

```python
from datetime import datetime

tickets = [
    {"id": "T1", "created": "2026-01-05", "customer": "C1", "label": "billing"},
    {"id": "T2", "created": "2026-03-10", "customer": "C2", "label": "tech"},
    {"id": "T3", "created": "2026-08-20", "customer": "C1", "label": "billing"},
    {"id": "T4", "created": "2026-10-02", "customer": "C3", "label": None},  # open
]


def temporal_split(rows, train_end, test_start):
    def day(r):
        return datetime.fromisoformat(r["created"])
    closed = [r for r in rows if r["label"] is not None]
    train = [r for r in closed if day(r) < datetime.fromisoformat(train_end)]
    test = [r for r in closed if day(r) >= datetime.fromisoformat(test_start)]
    return train, test


train, test = temporal_split(tickets, "2026-07-01", "2026-08-01")
print([t["id"] for t in train], [t["id"] for t in test])  # ['T1', 'T2'] ['T3']

# Point-in-time aggregate: prior tickets from the same customer.
def prior_count(rows, ticket):
    return sum(
        1 for r in rows
        if r["customer"] == ticket["customer"] and r["created"] < ticket["created"]
    )


print(prior_count(tickets, tickets[2]))  # 1 (T1, not T3 itself)
```

## Common pitfalls

- **Random splits on time-ordered data.** They let the model interpolate between neighbouring days, which production never allows.
- **Testing on a single week.** Holidays, outages and product launches make one week unrepresentative. Use several test windows if you can.
- **Tuning on the test set.** Every decision made after looking at test results turns the test set into a validation set. Keep a final test untouched until the end.
- **Forgetting label delay.** Labels such as “churned within 30 days” are only known 30 days later, so the gap must be at least that long.

## Key takeaways

- Split the way you will deploy: train on the past and test on the future, keeping related rows together.
- Every feature must be computable at the prediction timestamp. Audit each one.
- Rebuild features from point-in-time snapshots rather than current exports.
- Exclude unresolved outcomes and leave a gap between training and test periods.

## Check your understanding

1. How would you test performance on customers who have never appeared before?
2. Your validation accuracy is 99% and production accuracy is 70%. List three leakage checks you would run first.
3. Why does a gap between the training and test periods help when labels arrive late?
4. Is “number of tickets the customer has opened in total” a safe feature? Under what condition?

<details markdown="1">
<summary>Answers</summary>

1. Within the test period, keep only tickets from customers with no tickets in the training period, and report that slice separately. This combines a temporal split with a grouped split by customer.
2. Examples: train single-feature models to find suspiciously strong predictors; check feature timestamps against arrival time; check for duplicate or near-duplicate text across the split; confirm that preprocessing was fitted on training data only.
3. Tickets near the end of the training window may not have final labels yet. The gap ensures that training labels are settled, and it mirrors the real delay between freezing data and deploying.
4. Only if it is computed point-in-time, counting tickets opened *before* the current ticket's arrival. Computed at export time, it includes future tickets.

</details>

*Last reviewed: 2026-12-16*

**Next** → [Chapter 2 lab](homework/questions.md)
