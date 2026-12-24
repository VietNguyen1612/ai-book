[Back to chapter](README.md) | [Back to book](../../README.md)

# 11.3 Monitoring and drift

Monitor input mix and outcomes by segment. A change in inputs is a reason to investigate. Delayed labels help determine whether quality changed.

A model that passed every evaluation can still degrade after launch. Customers start writing about a new product, a policy changes, a marketing campaign brings in a different audience, or an upstream system changes a field format. **Monitoring** watches the running system for these changes, and **drift** is the name for the world moving away from the data the system was built on. This lesson covers what to watch, how to measure shift, and how to avoid being fooled by changes in traffic mix.

## Learning objectives

After this lesson you can:

- design monitoring across system health, inputs, outputs and outcomes;
- distinguish covariate shift, prior shift and concept drift;
- quantify a distribution shift with the population stability index;
- separate genuine quality changes from mix changes using segment-level and mix-adjusted metrics.

## Four layers of monitoring

| Layer | Examples | Available |
|---|---|---|
| System health | Error rate, latency percentiles (11.1), timeouts, cost per ticket | Immediately |
| Inputs | Language mix, product mix, ticket length, share of new customers, retrieval score distributions | Immediately |
| Outputs | Queue distribution, abstention rate, validation failures, draft length, citation count | Immediately |
| Outcomes | Agent edit or rejection rate, reopen rate, resolution time, audited correctness | Hours to weeks later |

Outcome metrics are what you care about, but they arrive late and are noisy. Input and output metrics arrive instantly and serve as **early warnings**: they do not prove that quality fell, but they tell you where to look.

## Kinds of drift

- **Covariate shift**: the inputs change, but the right answer for a given input does not. More French tickets, a new device model, longer messages.
- **Prior (label) shift**: the mix of correct answers changes. During an outage, the share of urgent tickets jumps (recall lesson 1.2 on how this moves precision).
- **Concept drift**: the right answer for the *same* input changes. A policy update makes “Can I return this after 20 days?” go from yes to no. Retrieval-based systems handle this well *if* the index is updated (8.1). Fine-tuned behavior does not.

## Measuring shift: the population stability index

The **PSI** compares a feature's distribution in a reference period (for example, the evaluation data) with the current period, over the same bins:

```
PSI = Σ over bins (actual% − expected%) × ln(actual% / expected%)
```

Common rules of thumb: below 0.1 is little change, 0.1–0.25 is moderate, and above 0.25 is a major shift. They are heuristics, so tune alerts to your own history. Use small floors for empty bins, since ln(0) is undefined.

For the language mix moving from 90/10 to 50/50 English/French:

PSI = (0.5 − 0.9) ln(0.5/0.9) + (0.5 − 0.1) ln(0.5/0.1) ≈ 0.235 + 0.644 ≈ **0.88**, a major shift that warrants investigation.

## Worked example

English tickets score 90% and French tickets 70%. Increasing the French share from 10% to 50% lowers the combined score from 88% to 80% even if both segment scores stay fixed.

Step by step:

| Period | English share × score | French share × score | Combined |
|---|---|---|---|
| Before | 0.9 × 0.90 = 0.81 | 0.1 × 0.70 = 0.07 | **0.88** |
| After | 0.5 × 0.90 = 0.45 | 0.5 × 0.70 = 0.35 | **0.80** |

The dashboard shows an 8-point drop. Nothing about the model changed: each language performs exactly as before. The drop is entirely a **mix effect**.

The reverse also happens. A real decline inside a segment can be hidden by a mix shift toward an easier segment. Either way, an aggregate alone cannot tell you whether the model got worse.

### Mix-adjusted reporting

To isolate quality changes, report:

1. **Per-segment scores** (English 90% → 90%, French 70% → 70%).
2. **A mix-adjusted score**: reweight current segment scores to the *reference* mix. Here 0.9 × 0.90 + 0.1 × 0.70 = **0.88**. It is unchanged, confirming that quality held.
3. **The mix itself**, as its own metric with a PSI alert.

Then the right response becomes clear. Quality did not fall, but French traffic grew fivefold, so improving French performance is now worth far more than before. That is a product decision, not an incident.

## Delayed and partial labels

Outcomes arrive late (a reopen may take a week) and only for some tickets (audits sample a fraction). Practical approaches:

- **Proxy metrics** available quickly, such as agent edit distance on drafts. Validate periodically that they track audited quality.
- **Steady audit sampling**: a fixed number of randomly selected tickets per segment per week, labeled with the rubric (10.3), so that each segment has enough labels.
- **Cohort reporting by arrival date**: report a week's quality once its labels have matured, and mark recent weeks as provisional.

## Alerts that people act on

- Alert on **sustained** changes (for example, several consecutive hours) rather than single noisy points.
- Include **context**: the segment, a sample of affected tickets, and the release ID (11.2).
- Route each alert to an **owner** with a runbook: check recent releases, check upstream data, check index freshness, compare segment scores.
- Review alert quality: an alert that fires weekly and is always ignored should be fixed or removed.

## In Python

```python
import math


def psi(expected, actual, floor=1e-4):
    total = 0.0
    for e, a in zip(expected, actual):
        e, a = max(e, floor), max(a, floor)
        total += (a - e) * math.log(a / e)
    return total


def combined(shares, scores):
    return sum(s * q for s, q in zip(shares, scores))


reference_mix, current_mix = [0.9, 0.1], [0.5, 0.5]
scores = [0.90, 0.70]  # English, French, unchanged

print(round(psi(reference_mix, current_mix), 2))           # 0.88
print(round(combined(reference_mix, scores), 2))           # 0.88 before
print(round(combined(current_mix, scores), 2))             # 0.8 after (raw)
print(round(combined(reference_mix, scores), 2))           # 0.88 mix-adjusted

# A real decline hidden by mix: French drops to 0.60 while traffic shifts to English.
print(round(combined([0.95, 0.05], [0.90, 0.60]), 3))     # 0.885, looks better than 0.88
```

## Common pitfalls

- **Only aggregate metrics**, which cannot separate mix from quality.
- **Waiting for outcome labels** before looking at anything, which is too slow to catch incidents.
- **Treating every input shift as a model failure.** Shift is a reason to investigate, not a verdict.
- **Too few labels per segment** to detect changes in small but important groups.
- **Forgetting the index.** Concept drift in policies needs an index refresh, not a retrained model.

## Key takeaways

- Monitor system health, inputs and outputs immediately, and outcomes as labels mature.
- Covariate shift, prior shift and concept drift have different causes and different fixes.
- PSI quantifies distribution shift. Treat its thresholds as heuristics.
- Report per-segment and mix-adjusted metrics alongside the aggregate, so mix effects are not mistaken for quality changes.

## Check your understanding

1. How would you report a quality trend with the original traffic mix held constant?
2. Urgent tickets rise from 5% to 20% during an outage. Which kind of drift is this, and what happens to the precision of the urgency flagger?
3. The refund window changes from 30 to 14 days. Which kind of drift is this, and what is the fix for a RAG assistant?
4. Why is agent edit distance useful as a proxy, and what must you do to keep trusting it?

<details markdown="1">
<summary>Answers</summary>

1. Compute each segment's current score, then weight those scores by the *reference period's* segment shares (direct standardization). Report this mix-adjusted score next to the raw aggregate and the per-segment scores, and show the mix itself.
2. Prior (label) shift. With recall and false-positive rate unchanged, precision *rises*, because a larger share of flags are true urgent tickets (lesson 1.2). Flag volume rises too, which may exceed reviewer capacity.
3. Concept drift: the correct answer to the same question changed. Update the policy document, re-index (replacing old chunks or marking them with `effective_to`), and add regression cases for the new window.
4. It is available immediately for every draft and correlates with quality, since heavy edits suggest a poor draft. But the relationship can drift, for example if agents start editing for style, so periodically compare it with rubric-audited quality on a sample.

</details>

*Last reviewed: 2026-12-16*

**Next** → [11.4 Quantization, distillation and speculative decoding](smaller-and-faster-models.md)
