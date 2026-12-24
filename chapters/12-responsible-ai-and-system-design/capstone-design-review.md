[Back to chapter](README.md) | [Back to book](../../README.md)

# 12.4 Capstone design review

Design a workflow from ticket arrival to a reviewer-approved draft. Specify a baseline, failure budget, release criteria and rollback owner.

This lesson brings the whole book together. You will assemble the support assistant, from routing (Part II) through retrieval and drafting (Part IV) to operations and safeguards (Part V), and then make the decision a real team must make: **ship a limited release or not**. A design review is not a demo. Its job is to surface assumptions, failure modes and costs while they are still cheap to change.

## Learning objectives

After this lesson you can:

- describe an end-to-end AI workflow with explicit boundaries between model, application and humans;
- set a baseline, a failure budget and quantitative release criteria;
- compute net value from a pilot, including correction costs, and separate it from quality gates;
- write a one-page release decision with rollback triggers and an owner.

## The end-to-end design

```
ticket arrives
   │
   ├─► router (Ch. 3–4): queue + confidence ──► low confidence ──► human triage
   │
   ├─► retrieval (Ch. 8): region/date filters ─► hybrid search ─► rerank ─► top 5
   │
   ├─► drafter (Ch. 7, 9): structured output with citations
   │        └─► validation (9.1, 8.3): schema, references, metadata, forbidden content
   │                 └─► fail ──► one retry ──► fail ──► human-only path
   │
   ├─► abstention (8.3): insufficient evidence ──► hand-off note to agent
   │
   └─► agent reviews draft (12.2) ──► edit / accept / reject ──► customer
                │
                └─► logs with release ID (11.2) ──► monitoring by segment (11.3)
                                                 └─► error analysis (10.1)
```

For each box, the design document states: inputs, outputs, owner, failure behavior, and the metric that tells you it is working.

## The review checklist

| Area | Questions the design must answer | Book reference |
|---|---|---|
| Problem | What decision or task is assisted? For whom? What happens today? | 3.1 |
| Data | What is one example? How are labels defined? Is anything leaked? | 2.1–2.3 |
| Baseline | What does the current process achieve, in time and quality? | 3.1 |
| Metrics | Which metrics, at which thresholds, with which uncertainty? | 4.1–4.3 |
| Evidence | Where do facts come from? How are they versioned and filtered? | 8.1–8.3 |
| Interface | What does the model output? How is it validated? | 9.1 |
| Actions | Which tools exist? Who authorizes side effects? | 9.2–9.3 |
| Security | Which inputs are untrusted? What can a fooled model still do? | 9.5 |
| Evaluation | Regression set, slices, rubric, judge validation | 10.1, 10.3 |
| Operations | Latency targets, release manifest, rollout plan, monitoring | 11.1–11.3 |
| Privacy | Data flow map, minimization, deletion path | 12.1 |
| Fairness and oversight | Per-group metrics, reviewer attention checks | 12.2 |
| Regulation | Role, classification of the use, system record | 12.3 |
| Release | Criteria, failure budget, rollback triggers, owner | this lesson |

## Baselines, failure budgets and release criteria

- **Baseline.** The current human process, measured on the same tickets: handle time per ticket, correction or reopen rates, customer satisfaction.
- **Failure budget.** The maximum rate of each serious failure you will accept in the limited release, decided *before* seeing results. For example: unsupported factual claims in sent replies ≤ 0.5%, privacy incidents = 0, missed urgent escalations no worse than baseline.
- **Release criteria.** Quantitative conditions for expanding the release, each with a measurement method and sample size, for example: “Net handle time reduced by ≥ 10% with the 95% interval excluding zero, on ≥ 500 pilot tickets, with all failure budgets met.”
- **Rollback triggers and owner.** Conditions that revert to the previous manifest immediately (lesson 11.2), and a named person who can execute it.

Writing these before the pilot prevents the most common failure of AI launches: moving the goalposts after seeing the numbers.

## Worked example

In a pilot of 500 tickets, drafting saves 30 seconds each but 25 corrections cost four extra minutes each. Gross savings are 250 minutes. Net savings are 150 minutes before infrastructure costs. A separate quality gate should still block unsupported claims.

Step by step:

1. **Gross savings.** 500 × 30 s = 15,000 s = **250 minutes**.
2. **Correction cost.** 25 drafts needed substantial fixes, each costing 4 extra minutes: 25 × 4 = **100 minutes**.
3. **Net savings.** 250 − 100 = **150 minutes**, or 18 seconds per ticket on average.
4. **Infrastructure and maintenance.** Model calls, retrieval, monitoring and engineering time must be subtracted. If model costs are $0.02 per ticket, the pilot cost $10 in calls, cheap compared with 150 agent-minutes. But the engineering and on-call time to run the system belongs in the full business case.
5. **Uncertainty.** With 500 tickets, the savings estimate has an interval (lesson 4.3). Resample by agent and day, because some agents use drafts much more effectively than others.
6. **The quality gate is separate.** Suppose reviewers caught an unsupported policy claim in 3 of the 25 corrected drafts. Suppose also that a seeded-flaw audit (12.2) shows reviewers catch only 70% of such claims. The 3 are the flaws that were *caught*, not all the flaws that existed. The pilot probably contained about 3 / 0.7 ≈ 4.3 flawed drafts, so about 1.3 slipped through, and the estimated rate of unsupported claims *reaching customers* is 1.3 / 500 ≈ 0.26%. That is within a 0.5% budget here. If it exceeded the budget, the release would be blocked **no matter how much time it saved**. Time savings and quality gates are not traded against each other.

## Writing the release decision

A one-page decision document has a fixed structure:

1. **Decision.** Ship to X% of tickets in queues Y, or do not ship, or extend the pilot.
2. **Evidence.** Baseline against pilot on the agreed metrics, with intervals, plus per-segment results.
3. **Failure budgets.** Each budget, its measured rate, and pass or fail.
4. **Known risks and mitigations**, such as small-sample segments under extra review, or a policy area with missing documentation excluded.
5. **Rollback triggers and owner.** Specific thresholds and a name.
6. **Next review date** and what would change the decision.

## In Python

```python
def net_seconds(tickets, saved, corrections, penalty):
    return tickets * saved - corrections * penalty


def leak_rate(caught, tickets, catch_rate):
    flawed = caught / catch_rate  # the caught flaws are only part of the total
    return flawed * (1 - catch_rate) / tickets


def release_decision(metrics, budgets):
    failures = [k for k, limit in budgets.items() if metrics[k] > limit]
    if failures:
        return "do not ship", failures
    if metrics["net_minutes"] <= 0:
        return "do not ship", ["no net time savings"]
    return "ship limited release", []


net = net_seconds(500, 30, 25, 240)
print(net / 60)  # 150.0 minutes
metrics = {
    "net_minutes": net / 60,
    "unsupported_claim_rate": leak_rate(3, 500, 0.7),
    "privacy_incidents": 0,
}
budgets = {"unsupported_claim_rate": 0.005, "privacy_incidents": 0}
print(round(metrics["unsupported_claim_rate"], 4))  # 0.0026
print(release_decision(metrics, budgets))           # ('ship limited release', [])
```

## Common pitfalls

- **Demo-driven decisions**, where a few impressive examples replace measured criteria.
- **Criteria set after the results**, or quietly relaxed when missed.
- **Gross savings only**, ignoring correction time and maintenance.
- **Counting only the flaws reviewers caught.** Divide by the measured catch rate to estimate how many there really were.
- **Trading safety for speed**, for example treating unsupported claims as acceptable because time savings are large.
- **No owner for rollback**, so problems trigger discussion instead of action.

## Key takeaways

- Document the workflow end to end, with owners, failure behavior and a metric for every component.
- Fix the baseline, failure budgets and release criteria before the pilot.
- Compute net value by subtracting correction and running costs from gross savings, and report uncertainty.
- Quality and safety gates are separate from value: a release that breaks a failure budget does not ship, however much time it saves.

## Check your understanding

Write a one-page release decision. Include one outcome that forces rollback even if the team saves time.

Use the structure above and the pilot numbers from the worked example. Then answer:

1. If corrections took 6 minutes each instead of 4, what would the net savings be?
2. In a second pilot of 500 tickets, reviewers again catch 3 unsupported claims, but their seeded-flaw catch rate has fallen from 70% to 40%. Recompute the leak rate. Does the release still pass a 0.5% budget?
3. Give one example of a rollback trigger that is unrelated to time savings.

<details markdown="1">
<summary>Answers</summary>

1. 250 − 25 × 6 = **100 minutes**, still positive but a third lower. Correction cost is a key sensitivity in the business case.
2. 3 / 0.4 = 7.5 flawed drafts, of which 4.5 slipped through: 4.5 / 500 = **0.9%**, which **fails**. The number of caught claims did not change, so a dashboard showing only that count would look stable while the leak rate more than tripled. Stop the release and fix the oversight design (12.2) first.
3. Examples: any confirmed privacy incident (for example, another customer's data in a draft); unsupported-claim rate in sent replies above 0.5% over a rolling week; missed-urgent-escalation rate above baseline for any language segment; validation-failure rate above 5%.

</details>

*Last reviewed: 2026-12-24*

**Next** → [Chapter 12 lab](homework/questions.md)
