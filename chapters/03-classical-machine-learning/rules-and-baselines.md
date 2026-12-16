[Back to chapter](README.md) | [Back to book](../../README.md)

# 3.1 Rules and baselines

A baseline sets a measurable target. Compare a majority prediction with a simple keyword rule on the same held-out tickets.

Before training any model, you need to know what “good” looks like. A **baseline** is the simplest reasonable approach to the task. It tells you how hard the problem is, it catches pipeline bugs, and it sets the bar a learned model must clear to justify its cost. Teams that skip baselines often ship a complex model that is no better than one line of code.

## Learning objectives

After this lesson you can:

- build a majority-class baseline, a keyword rule and a current-process baseline;
- explain why accuracy alone misleads on imbalanced data;
- compare approaches on the same held-out set using per-class error counts;
- decide what improvement would justify replacing a rule with a model.

## Three baselines every project needs

### 1. Majority class

Always predict the most common label. It needs no features and it takes no effort. Its accuracy equals the share of the most common class. If a sophisticated model cannot beat it, something is wrong with the features, the labels or the code.

### 2. A simple rule

A few lines of domain knowledge, for example:

```
if text contains any of {"urgent", "outage", "down", "can't log in", "security"}:
    predict "urgent"
else:
    predict "routine"
```

Rules are transparent, fast and easy to change. They are also brittle: they miss paraphrases (“nothing loads”) and fire on negations (“not urgent, just curious”).

### 3. The current process

If humans or an existing system already make the decision, their historical performance is the baseline that matters most to the business. A model that beats majority-class but loses to the current triage team does not ship.

## Why accuracy misleads

**Accuracy** is the fraction of predictions that are correct. On imbalanced data it rewards ignoring the rare class, and the rare class is usually the one you care about.

## Worked example

If 90 of 100 tickets are routine, always predicting routine scores 90% accuracy and misses all ten urgent requests. Count misses and unnecessary escalations separately before selecting a winner.

Evaluate three approaches on the same 100 held-out tickets (10 urgent, 90 routine):

| Approach | Urgent caught | Urgent missed | Routine escalated | Accuracy |
|---|---|---|---|---|
| Always routine | 0 | 10 | 0 | 90% |
| Keyword rule | 7 | 3 | 12 | 85% |
| Current triage team | 8 | 2 | 5 | 93% |

Reading the table:

- **Always routine** has higher accuracy than the keyword rule, yet it is useless for urgent tickets.
- **Keyword rule** catches 7 of 10 urgent tickets, at the cost of 12 unnecessary escalations.
- **Current triage** is better on both kinds of error. A model must beat *this* row to replace people, or match it more cheaply to assist them.

Whether a miss is worse than an unnecessary escalation is a business decision, not a statistical one. If a missed outage costs ten times as much as a wasted escalation, then the keyword rule's errors cost 3 × 10 + 12 × 1 = 42 units, against 100 for always-routine and 25 for current triage. Chapter 4 formalizes this with expected costs.

## Using baselines well

- **Same data, same split.** Every approach is scored on the identical held-out tickets. Different test sets make comparisons meaningless.
- **Report per-class errors.** Use a confusion table or at least the misses and false alarms separately, not one summary number.
- **Inspect disagreements.** Tickets that the rule gets right and the model gets wrong (and vice versa) teach you more than the aggregate scores do.
- **Keep the rule around.** Rules make excellent fallbacks when the model is unavailable, and their outputs make useful features.

## In Python

```python
URGENT_TERMS = ("urgent", "outage", "down", "can't log in", "security")


def majority(texts):
    return ["routine"] * len(texts)


def keyword_rule(texts):
    return ["urgent" if any(t in s.lower() for t in URGENT_TERMS) else "routine"
            for s in texts]


def error_counts(actual, predicted, positive="urgent"):
    caught = sum(a == p == positive for a, p in zip(actual, predicted))
    missed = sum(a == positive != p for a, p in zip(actual, predicted))
    false_alarms = sum(p == positive != a for a, p in zip(actual, predicted))
    return {"caught": caught, "missed": missed, "false_alarms": false_alarms}


texts = ["Site is DOWN for everyone", "How do I change my avatar?",
         "nothing loads after update", "not urgent, just a question"]
actual = ["urgent", "routine", "urgent", "routine"]
print(error_counts(actual, majority(texts)))
print(error_counts(actual, keyword_rule(texts)))
```

The keyword rule catches “DOWN”, misses the paraphrase “nothing loads”, and raises a false alarm on “not urgent”, which shows both of its weaknesses in four tickets.

## Common pitfalls

- **Reporting only accuracy** on an imbalanced task.
- **Comparing on different data**, for example a rule evaluated on last year and a model on last month.
- **Skipping the current-process baseline**, the only one the business really cares about.
- **Overfitting the rule.** Adding keywords until the test set is perfect turns the test set into training data. Tune rules on validation data, as you would a model.

## Key takeaways

- A baseline gives a measurable target and a sanity check for your pipeline.
- Majority-class accuracy equals the majority share, so on imbalanced data accuracy is a poor guide.
- Compare approaches on the same held-out set with misses and false alarms reported separately.
- The current human or system process is usually the baseline that decides whether a model ships.

## Check your understanding

1. What baseline would capture an existing manual triage process?
2. A model reaches 91% accuracy on the table above's test set. What else do you need to know before declaring it better than the current triage team?
3. Why do rules make good fallbacks even after a model ships?
4. A teammate adds the word “help” to the urgent rule and recall jumps. What do you expect to happen to precision?

<details markdown="1">
<summary>Answers</summary>

1. The decisions humans actually made, taken from historical first-assignment or escalation logs and scored against the same labels on the same held-out tickets. Ideally, also measure how long those decisions took.
2. Its misses and false alarms separately, and the cost of each. 91% accuracy could mean catching every urgent ticket with 9 false alarms, or catching none.
3. They are fast, predictable, dependency-free and understood by the team. When the model service is down or returns invalid output, a rule keeps the desk running at baseline quality.
4. It will drop sharply. “Help” appears in a large share of routine tickets, so many more routine tickets get escalated.

</details>

*Last reviewed: 2026-12-16*

**Next** → [3.2 Linear and logistic models](linear-and-logistic-models.md)
