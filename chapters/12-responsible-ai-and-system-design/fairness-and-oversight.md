[Back to chapter](README.md) | [Back to book](../../README.md)

# 12.2 Fairness and oversight

Measure service quality across meaningful user groups. Include denominators and explain the consequence of each error to the people affected.

An assistant that works well on average can still work badly for particular customers: those writing in a less common language, those using older devices, those whose problems are described differently. Averages hide this. And human oversight, the reviewer who “checks the draft”, only protects anyone if the reviewer actually checks. This lesson covers how to measure quality across groups honestly and how to make oversight real rather than ceremonial.

## Learning objectives

After this lesson you can:

- choose groups to compare and report per-group error rates with denominators and uncertainty;
- relate each error type to its consequence for the affected people;
- recognize the limits of small samples and avoid both false alarms and false reassurance;
- detect automation bias and design oversight that keeps reviewers engaged.

## Which groups?

Fairness analysis starts by asking who could be served worse. For a support assistant, candidate groups include:

- **language** and dialect;
- **channel**: email, chat or phone transcript;
- **region**, which determines applicable policies;
- **customer tenure**: new customers lack history features;
- **accessibility needs**, for example customers using screen readers or dictation, whose text looks different;
- **product line**, including older or niche products.

Some sensitive attributes (such as age or ethnicity) are usually not collected, and you should not start collecting them just for analysis without a legal and ethical basis. Proxies such as language or region are often more relevant to support quality anyway, but they can also correlate with protected characteristics, which is a reason to measure them carefully.

## Report rates, denominators and consequences

For each group, report the **counts** behind every rate:

| Group | Urgent tickets | Missed | Miss rate | 95% interval (approx.) |
|---|---|---|---|---|
| English | 100 | 2 | 2% | 0.5%–7% |
| Portuguese | 10 | 2 | 20% | 6%–51% |

Then connect each error type to its consequence. A missed urgent ticket means a customer locked out of their account waits hours longer. A false escalation costs a reviewer a few minutes. Those are not symmetric, and the people bearing the cost are different. Choose which error rates to equalize (or bound) based on who is harmed and how.

Common criteria include equal miss rates (recall) across groups, equal false-alarm rates, and equal precision. When base rates differ between groups, these criteria generally cannot all hold at once. Pick the one that matches the harm, and state the choice.

## Worked example

A router misses 2 of 100 urgent requests in one language and 2 of 10 in another. Equal miss counts conceal rates of 2% and 20%. Review the smaller sample and collect more cases before drawing a stable conclusion.

Step by step:

1. **Counts alone mislead.** “2 misses each” sounds equal. The rates, 2% and 20%, differ tenfold.
2. **Rates alone also mislead.** With only 10 urgent Portuguese tickets, the interval is wide (roughly 6% to 51%). The true rate could be close to English or much worse.
3. **Read the cases.** Look at the 2 misses and the 8 catches. Do the misses share a pattern, such as urgency expressed with words the keyword features never learned (“urgente”, “não consigo entrar”)?
4. **Collect more evidence.** Pull more Portuguese urgent tickets from a longer period, or label a targeted sample, until the interval is narrow enough to decide.
5. **Act proportionately in the meantime.** If the consequence of a miss is serious, a temporary safeguard such as routing all Portuguese tickets with low router confidence to human triage is reasonable while the evidence accumulates.

## Small samples, both ways

- **False alarms.** Test 30 groups and a few will look worse by chance. Decide in advance which groups matter, and confirm apparent gaps with more data.
- **False reassurance.** “No significant difference” with 10 cases is not evidence of fairness. It is evidence of too little data. Report intervals so readers can see how much is unknown.

## Human oversight

“A human reviews every draft” is a common safeguard. It works only if reviewers are able and willing to catch errors.

### Automation bias

People tend to accept a system's suggestion, especially when it is usually right, when they are busy, and when rejecting it takes more effort than accepting it. Signs that review has become a rubber stamp:

- acceptance rates near 100%;
- review times too short to have read the draft (for example, under 5 seconds for a 200-word reply);
- the same acceptance rate for high- and low-confidence suggestions;
- errors found in later audits that reviewers had approved.

### Designing real oversight

- **Seeded checks.** Occasionally insert known-flawed drafts (clearly logged as tests) and measure how many reviewers catch. This is the only direct way to measure attention.
- **Show uncertainty.** Highlight low-confidence suggestions and uncited claims, so effort goes where it is needed.
- **Make disagreement cheap.** One click to reject with a reason, without penalizing reviewers for slowing down.
- **Sustainable workload.** Oversight fails when the queue is too long. Use the capacity reasoning from [lesson 4.2](../04-evaluation-and-experiment-design/calibration-and-decisions.md).
- **Feedback loop.** Reviewer rejections and reasons feed error analysis (10.1).

## In Python

```python
import math


def wilson(k, n, z=1.96):
    """Approximate 95% interval for a proportion k/n (Wilson score interval)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(centre - half, 3), round(centre + half, 3)


for group, missed, total in [("English", 2, 100), ("Portuguese", 2, 10)]:
    print(group, f"{missed}/{total}", f"{missed / total:.0%}", wilson(missed, total))


def rubber_stamp_signals(reviews, min_seconds=5):
    accepted = [r for r in reviews if r["accepted"]]
    fast = [r for r in accepted if r["seconds"] < min_seconds]
    seeded = [r for r in reviews if r.get("seeded_flaw")]
    caught = sum(not r["accepted"] for r in seeded)
    return {
        "acceptance_rate": len(accepted) / len(reviews),
        "fast_accept_share": len(fast) / max(len(accepted), 1),
        "seeded_catch_rate": caught / max(len(seeded), 1),
    }


reviews = ([{"accepted": True, "seconds": 3}] * 90
           + [{"accepted": True, "seconds": 40}] * 8
           + [{"accepted": True, "seconds": 2, "seeded_flaw": True}] * 2)
print(rubber_stamp_signals(reviews))
```

In this simulated queue, every draft is accepted, most within 3 seconds, and both seeded flaws slipped through. Oversight exists on paper only.

## Common pitfalls

- **Reporting only overall accuracy.**
- **Percentages without counts**, or counts without rates.
- **Treating “not significant” on tiny groups as proof of fairness.**
- **Assuming that human review equals oversight** without measuring reviewer attention.
- **Collecting sensitive attributes without a basis**, creating new privacy risks (lesson 12.1).

## Key takeaways

- Measure quality per meaningful group, and report counts, rates and intervals.
- Tie each error type to its real consequence, and choose fairness criteria accordingly.
- Small groups need more data before conclusions, and proportionate safeguards while you collect it.
- Human oversight must be measured: watch acceptance rates and review times, and use seeded checks.

## Check your understanding

1. How could you detect a queue where reviewers always accept suggestions without reading them?
2. Group A has 3 misses in 150 urgent tickets and group B has 1 miss in 12. Compute both miss rates and say what you would conclude.
3. Why might equalizing precision across groups conflict with equalizing recall?
4. What is a proportionate safeguard while you gather more evidence about a possible disparity?

<details markdown="1">
<summary>Answers</summary>

1. Measure acceptance rates and time-to-accept per reviewer and per queue, compare acceptance of high- and low-confidence suggestions, and insert seeded drafts with known flaws to measure the catch rate directly. Near-100% acceptance, very short review times and missed seeded flaws together indicate rubber-stamping.
2. A: 3/150 = 2%. B: 1/12 ≈ 8%. B's interval is very wide (roughly 1.5%–35%), so the data cannot yet say whether B is worse. Read the case, gather more B tickets, and consider a temporary safeguard if misses are costly.
3. When groups have different base rates of urgency, a single flagger cannot in general have both equal precision and equal recall across them (lesson 1.2 shows how precision depends on base rate). Enforcing one usually shifts the other.
4. For example, route that group's low-confidence or borderline tickets to human triage, lower the escalation threshold for that group, or add the group to the weekly audit sample. All of these limit harm without waiting for perfect evidence.

</details>

*Last reviewed: 2026-12-16*

**Next** → [12.3 Regulation and documentation](regulation-and-documentation.md)
