[Back to chapter](README.md) | [Back to book](../../README.md)

# 10.3 Human and automated evaluation

Use deterministic checks for measurable constraints and a written rubric for judgment. Randomize candidate order and compare reviewers on a shared sample.

Earlier chapters scored routers with exact labels: the queue is right or wrong. A drafted reply has no single correct answer. Two very different replies can both be good, and a reply can be fluent, polite and wrong. Evaluating generated text needs a layered approach: code for what can be checked mechanically, trained people with a rubric for judgment, and model-based judges only once they have been shown to agree with those people.

## Learning objectives

After this lesson you can:

- separate checks that code can make from judgments that need a rubric;
- write a rubric with anchored levels and worked examples;
- run pairwise comparisons that control for position bias;
- measure reviewer agreement and validate an automated judge against humans before trusting it.

## Layer 1: deterministic checks

Anything that can be stated precisely should be checked by code, on every output, every time:

| Check | Example |
|---|---|
| Format | Valid JSON, required fields present |
| References | Every cited ID was in the retrieved set (9.1) |
| Metadata consistency | Cited passages match the ticket's region and date (8.3) |
| Forbidden content | No internal notes, no full card numbers, no promises of compensation above limits |
| Length | Reply within the agreed range |
| Required elements | Includes a greeting, the ticket number and a next step |

These checks are cheap, exact and never get tired. They also define *failures* unambiguously: a draft with an invented citation fails, however good it reads.

## Layer 2: rubric-based human review

For qualities that need judgment, write a **rubric**: criteria, each with anchored levels and examples.

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Correctness | States something the evidence contradicts | Correct but incomplete, missing a condition | Correct and complete for this customer |
| Grounding | Key claims lack support | Supported, with minor uncited details | Every factual claim supported by a cited passage |
| Resolution | Does not address the request | Addresses it but the next step is unclear | Clear answer or next step |
| Tone | Inappropriate or robotic | Acceptable | Matches the house style guide |

Good rubrics:

- **Anchor each level with a real example** of a draft at that level.
- **Separate criteria**, so that a polite but wrong reply cannot score well overall.
- **Define gates.** Correctness 0 means the draft fails, whatever the other scores. Average scores hide the failures that matter.

### Pairwise comparison

When comparing two systems (old and new prompt, base and fine-tuned model), asking reviewers “which of these two drafts is better?” is often more reliable than absolute scores. Control for bias:

- **Randomize which side** each system appears on. Reviewers, and model judges especially, tend to favour one position.
- **Hide which system produced which draft.**
- **Allow “tie” or “both bad”**, so reviewers are not forced into false preferences.

## Measuring agreement

Before trusting scores, have reviewers label a shared sample independently and compare:

- **Raw agreement**: the share of items with the same label.
- **Cohen's kappa**: agreement corrected for chance (lesson 2.1).
- **Disagreement review**: read every disagreement and classify the cause, whether rubric ambiguity, missing knowledge or reviewer error.

## Worked example

Two reviewers agree on 45 of 50 drafts. All five disagreements concern partial refunds. Add worked examples for that category and score a new batch before trusting a model judge.

Step by step:

1. **Raw agreement** is 45 / 50 = 90%. That sounds good.
2. **Look at the label mix.** Suppose reviewer 1 marked 46 of 50 drafts “acceptable” and reviewer 2 marked 45. Reviewers with those rates would agree by chance on 0.92 × 0.90 + 0.08 × 0.10 ≈ 84% of drafts. Kappa ≈ (0.90 − 0.836) / (1 − 0.836) ≈ **0.39**, only fair. The reviewers agree on the easy drafts and much less on the few that matter.
3. **Read the disagreements.** All five are partial refunds, where the policy prorates by days remaining and the reviewers disagree on whether a draft that omits the proration formula is “correct”.
4. **Fix the rubric**, not the reviewers. Add an anchored example: “A partial-refund reply must state the prorated amount or the formula. Otherwise Correctness = 1.”
5. **Re-measure** on a fresh batch of 50 that includes enough partial refunds. Only when agreement is high on the categories that matter should you use these labels to validate an automated judge.

## Layer 3: automated (model-based) judges

A language model can apply a rubric at scale. This is often called “LLM-as-judge”. It is useful for fast iteration, but it inherits model weaknesses: position bias, preference for longer answers, leniency toward fluent text, and a tendency to favour outputs similar to its own style.

Validate before trusting:

1. Collect a **human-labeled calibration set** that includes the hard categories.
2. Run the judge with the *same rubric*, randomized order and fixed decoding settings.
3. Measure **agreement with humans** per criterion and per slice, not just overall.
4. Use the judge only where it agrees with humans about as well as humans agree with each other. Keep humans for the rest.
5. **Re-validate** whenever the judge model, its prompt, or the system being judged changes significantly.

A judge that approves 98% of drafts when humans approve 85% is not measuring quality. It is measuring fluency.

## Putting the layers together

```
every draft ──► deterministic checks ──fail──► blocked / retried
                     │ pass
                     ▼
       automated judge (validated) on all drafts ──► dashboards, regression gates
                     │
                     ▼
       human rubric review on a random sample + all judge-flagged drafts
                     │
                     ▼
       periodic agreement checks: human vs human, judge vs human
```

## In Python

```python
import random
from collections import Counter


def kappa(a, b):
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n ** 2
    return (p_o - p_e) / (1 - p_e)


# 50 drafts: 43 both acceptable, 2 both not, 5 disagreements (partial refunds).
r1 = ["ok"] * 43 + ["bad"] * 2 + ["ok"] * 3 + ["bad"] * 2
r2 = ["ok"] * 43 + ["bad"] * 2 + ["bad"] * 3 + ["ok"] * 2
print(sum(x == y for x, y in zip(r1, r2)) / 50, round(kappa(r1, r2), 2))


def pairwise_order(item_id, draft_a, draft_b, seed=0):
    """Randomize presentation order; keep the mapping to un-blind later."""
    rng = random.Random(f"{seed}:{item_id}")
    if rng.random() < 0.5:
        return (draft_a, draft_b), {"left": "A", "right": "B"}
    return (draft_b, draft_a), {"left": "B", "right": "A"}


print(pairwise_order("T-1", "draft from A", "draft from B")[1])
```

## Common pitfalls

- **Averaging away gates.** A mean score of 1.6 / 2 can hide a 10% rate of incorrect answers.
- **Fixed position** in pairwise comparisons.
- **Trusting raw agreement** when one label dominates.
- **An unvalidated judge** used as the release gate.
- **Evaluating with the same model that generated the drafts**, which tends to approve its own style.

## Key takeaways

- Check precisely stated constraints with code, on every output.
- Use anchored, criterion-separated rubrics with hard gates for human judgment.
- Randomize order and blind reviewers in pairwise comparisons.
- Measure agreement (kappa, not just raw agreement), fix the rubric where reviewers disagree, and validate automated judges against humans before relying on them.

## Check your understanding

1. What would 90% agreement hide if almost every draft were acceptable?
2. A model judge prefers the left-hand draft 64% of the time in randomized pairs. What does that tell you?
3. Why should correctness be a gate rather than one criterion in an average?
4. Name two checks in the support assistant that should never be delegated to a model judge.

<details markdown="1">
<summary>Answers</summary>

1. Chance agreement is very high when nearly everything is “acceptable”, so 90% may correspond to a low kappa. The reviewers might rarely agree on the few *unacceptable* drafts, which are exactly the ones that matter.
2. Since order was randomized, the true quality is balanced across sides, so the judge has a **position bias**. Its preferences partly reflect placement. Mitigate by judging both orders and combining, and measure bias regularly.
3. A wrong answer about a refund harms the customer regardless of tone or formatting. Averaging lets good scores elsewhere compensate for it. A gate makes incorrect drafts fail outright.
4. Examples: whether cited IDs exist in the retrieved set, whether the reply leaks card numbers or other sensitive data, JSON validity, length limits, and region or date consistency between cited passages and the ticket. All are deterministic and must be exact.

</details>

*Last reviewed: 2026-12-16*

**Next** → [Chapter 10 lab](homework/questions.md)
