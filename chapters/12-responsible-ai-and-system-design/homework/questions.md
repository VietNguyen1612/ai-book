[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 12 lab — Responsible AI and System Design

This lab has a short Python exercise, a release-review problem set and the capstone design exercise. Budget about 2–3 hours, most of it for the capstone.

## Python exercise

Implement `net_seconds(tickets, saved, corrections, penalty)` in [hw_net_seconds.py](hw_net_seconds.py). Compute total time saved in seconds after corrections. All durations are seconds.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/12-responsible-ai-and-system-design/homework/hw_net_seconds.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- Gross savings: `tickets × saved`.
- Correction cost: `corrections × penalty`.
- A negative result is valid. It means the assistant cost more time than it saved, and the function must not clamp it to zero.

### Hints

<details markdown="1">
<summary>Hint</summary>

It is one line of arithmetic. The test `net_seconds(1, 5, 1, 10) == -5` checks that you did not clamp.

</details>

### Stretch goals

1. Write `break_even_penalty(tickets, saved, corrections)`, the correction cost per draft at which net savings reach zero.
2. Write `leak_rate(flawed, tickets, catch_rate)` from [lesson 12.3](../capstone-design-review.md), and a `release_ok(...)` check that applies a failure budget independently of time savings.
3. Write `wilson(k, n)` from [lesson 12.2](../fairness-and-oversight.md) and report miss-rate intervals for two groups.

## Release-review problems

1. A pilot of 800 tickets saves 25 seconds per draft. 60 drafts need corrections costing 3 minutes each. Compute the net savings in minutes and per ticket.
2. In the same pilot, 4 drafts contained unsupported policy claims, and seeded checks show reviewers catch 75% of such claims. Estimate the share of tickets where an unsupported claim reaches a customer. Does it pass a 0.25% budget?
3. Spanish tickets: 3 urgent misses out of 20. English tickets: 4 out of 200. Compute both miss rates. What would you put in the release decision about Spanish tickets?
4. The pilot logs store full prompts for 90 days, including customer emails. Name two changes that reduce the privacy risk without losing the ability to replay failures.

<details markdown="1">
<summary>Answers</summary>

1. Gross: 800 × 25 = 20,000 s. Corrections: 60 × 180 = 10,800 s. Net = 9,200 s ≈ **153 minutes**, about **11.5 seconds per ticket**.
2. (4 / 800) × 0.25 = **0.125%**, which passes the 0.25% budget, with only modest margin given the small counts.
3. Spanish 15%, English 2%. The Spanish interval is wide (roughly 5%–36%), but even its lower end is above English. Exclude Spanish urgent detection from automation (or route all low-confidence Spanish tickets to human triage), collect more labeled Spanish cases, and set a review date.
4. Redact emails and other identifiers before logging, and store reference IDs and the inputs needed to re-render the prompt under access control. Shorten retention for full prompts (for example, 7 days) while keeping redacted logs longer. Restrict access and audit replay usage.

</details>

## Design exercise

Decide whether the assistant is ready for a limited release. Explain your decision using a concrete ticket and one case where your approach could fail.

This is the capstone. Produce a design document of two to four pages plus the one-page release decision from lesson 12.3. It should cover:

1. **Workflow diagram** from ticket arrival to the reviewer-approved draft, with an owner and failure behavior for each component.
2. **Data.** The observation unit, label definition, splits and leakage audit (Chapter 2).
3. **Baseline and metrics.** The current process, chosen metrics, thresholds and uncertainty (Chapters 3–4).
4. **Retrieval and generation.** Index design, filters, citation format, validation and abstention (Chapters 8–9).
5. **Evaluation.** Regression set, slices, rubric and judge validation (Chapter 10).
6. **Operations.** Latency targets, release manifest, rollout stages and monitoring by segment (Chapter 11).
7. **Privacy, fairness and oversight.** Data-flow map, deletion path, per-group results and reviewer attention checks (lessons 12.1–12.2).
8. **Release decision.** Failure budgets, criteria, rollback triggers and owner.
9. **A concrete ticket** traced through the entire system, and **one failure case** that your design does not fully prevent, with how you would detect it.

A strong submission is specific: real-looking numbers, named owners, explicit thresholds, and an honest account of what is still unknown.

**Next** → [Return to book index](../../../README.md)
