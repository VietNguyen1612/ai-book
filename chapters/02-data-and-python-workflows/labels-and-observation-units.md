[Back to chapter](README.md) | [Back to book](../../README.md)

# 2.1 Labels and observation units

Choose one row per routing decision. A ticket may have many replies, and splitting replies independently lets the same incident appear on both sides of a test.

Before any model, someone has to decide what a single example *is* and what the right answer for it *was*. Those two decisions, the observation unit and the label, determine what the model learns far more than the choice of algorithm. A wrong choice here cannot be fixed by tuning later.

## Learning objectives

After this lesson you can:

- choose an observation unit that matches the decision the model will make;
- write a label definition that two reviewers would apply the same way;
- recognize when duplicated or grouped records will inflate test scores;
- measure label quality with inter-annotator agreement.

## The observation unit

The **observation unit** is the thing one row describes. For the support desk, plausible candidates include:

| Candidate unit | One row per… | Suits the question… |
|---|---|---|
| Message | each customer or agent reply | “Is this reply abusive?” |
| Ticket | each ticket at arrival | “Which queue should this go to?” |
| Routing event | each time a ticket is (re)assigned | “Was this transfer necessary?” |
| Customer | each account | “Is this customer likely to churn?” |

The rule is simple: **one row per decision the deployed model will make, captured at the moment it makes it.** The router decides once, when the ticket arrives, so the unit is the ticket at arrival, not every message in its history.

### Why grouping matters

Suppose you export one row per message. A ticket with eight replies becomes eight rows that share the same customer, product and problem. A random split puts some of them in training and some in the test set. The model then “recognizes” the test incident from its siblings and scores well for the wrong reason. The test number measures memory, not generalization.

The same leak happens with:

- **Duplicate tickets.** A customer emails, then opens a chat about the same charge.
- **Templated messages.** Automated alerts that differ only by an order number.
- **Repeat customers.** A small number of very active accounts that dominate the data.

When rows share an underlying cause, split by that cause, that is by ticket, incident or customer. Lesson 2.3 covers splitting in detail.

## Defining the label

A **label** is the answer you want the model to reproduce. Ticket systems record several candidates, and each answers a different question:

- **First assignment.** The queue a person or rule chose on arrival. This label teaches the model to copy existing triage, including its mistakes.
- **Resolving team.** The team that closed the ticket. It is closer to the “right” queue, but it depends on events after arrival, such as escalations, customer replies and reassignments.
- **Expert relabel.** A reviewer reads the arrival-time text and picks the queue. It is the most faithful to the decision, but it is slow and has to be audited.

## Worked example

A ticket opens in billing and ends in account recovery. Training on the first assignment reproduces the initial mistake. Training on the resolving team answers a different question. Write the label definition before exporting examples.

Walk through the ticket's history:

1. **09:02.** Customer writes, “I was charged but can't log in to see the invoice.” The keyword rule sees “charged” and assigns **Billing**.
2. **09:40.** The billing agent finds the charge is correct but the account is locked, and transfers the ticket to **Account recovery**.
3. **11:15.** Account recovery resets the password and closes the ticket.

Three labels are available: Billing (first assignment), Account recovery (resolving team), or a relabel. A relabeler reading only the 09:02 text might reasonably pick either queue, because the message mentions both a charge and a login problem.

A useful written definition makes this decision explicit:

> **Label:** the queue that could resolve the customer's primary request without a transfer, judged from the text available at arrival. If two queues are equally plausible, label `needs_triage`.

Now the ticket becomes Account recovery (the invoice question is secondary), and the definition tells future annotators how to handle similar cases.

## Measuring label quality

Have two reviewers label the same sample independently, for example 100 tickets.

- **Raw agreement** is the fraction labeled identically.
- **Cohen's kappa** corrects for agreement expected by chance: κ = (p_o − p_e) / (1 − p_e), where p_o is the observed agreement and p_e is the agreement two random labelers with the same label frequencies would reach.

If reviewers agree 85% of the time but 80% of tickets are “General”, chance agreement is already high and κ may be low. Read the disagreements. They usually point to a gap in the definition, such as refunds for subscriptions versus one-off purchases, rather than to careless reviewers.

## In Python

```python
from collections import Counter

# One row per message, as exported from the ticket system.
messages = [
    {"ticket_id": "T1", "sent_at": "09:02", "text": "charged but can't log in"},
    {"ticket_id": "T1", "sent_at": "09:30", "text": "any update?"},
    {"ticket_id": "T2", "sent_at": "09:05", "text": "app crashes on launch"},
]

# Collapse to one row per ticket at arrival: keep the earliest message.
first = {}
for m in sorted(messages, key=lambda m: m["sent_at"]):
    first.setdefault(m["ticket_id"], m)
print(len(messages), "messages ->", len(first), "tickets")


def cohen_kappa(a, b):
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / (n * n)
    return (observed - expected) / (1 - expected)


r1 = ["billing", "billing", "tech", "general", "tech"]
r2 = ["billing", "account", "tech", "general", "tech"]
print(round(cohen_kappa(r1, r2), 2))  # 0.72
```

## Common pitfalls

- **Labeling the convenient field.** “Closing team” is easy to export but answers a post-hoc question.
- **Mixing units.** Some rows are tickets and some are messages, and the model sees inconsistent context lengths and duplicates.
- **Silent definition drift.** The billing team splits into “payments” and “subscriptions” mid-year. Old labels no longer match new ones, so record the taxonomy version with every label.
- **Hiding ambiguity.** Forcing every ticket into one queue teaches the model false confidence. An explicit `needs_triage` or multi-label option is often more honest.
- **Leaking identity.** Customer IDs, agent names and ticket numbers can let a model memorize rather than generalize.

## Key takeaways

- One row should correspond to one decision the deployed model will make, at the moment it makes it.
- Rows that share a ticket, incident or customer must stay on the same side of a split.
- Write the label definition, including tie-breaking rules, before exporting data.
- Measure agreement between reviewers and use disagreements to improve the definition.

## Check your understanding

1. How should a reopened ticket count if it concerns a different issue?
2. You have 10,000 messages from 2,000 tickets. Which number is your sample size for the router, and why?
3. Two reviewers agree on 90 of 100 tickets. Why might that still indicate a weak label definition?
4. Name one field in a ticket export that would be a perfect predictor in training and unavailable at arrival.

<details markdown="1">
<summary>Answers</summary>

1. As a new observation, because the router makes a new decision for a new problem. Keep a `parent_ticket_id` so both rows stay on the same side of any split, since they share a customer and context.
2. 2,000. The router makes one decision per ticket, and messages within a ticket are not independent evidence.
3. If 85 of the 100 are obvious “General” tickets, chance agreement is high. Kappa may be modest, and the 10 disagreements may all fall in one category the definition fails to cover.
4. Examples: the resolving team, the closing tag, the resolution note or the number of transfers. All of them are written after the routing decision.

</details>

*Last reviewed: 2026-12-16*

**Next** → [2.2 Features and preprocessing](features-and-preprocessing.md)
