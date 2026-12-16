[Back to chapter](README.md) | [Back to book](../../README.md)

# 10.1 Error analysis and datasets

Classify failures by the earliest step where a correct result became impossible. Use this breakdown to prioritize experiments.

When the assistant produces a bad draft, the tempting response is to change whatever is easiest: reword the prompt, switch models, or start fine-tuning. **Error analysis** replaces guessing with counting. Read the failures, assign each to the stage that broke, and let the counts decide where to spend effort. This lesson also covers how to turn that analysis into durable evaluation datasets.

## Learning objectives

After this lesson you can:

- sample and read failures systematically;
- assign each failure to the earliest broken stage of a pipeline;
- estimate the maximum gain from fixing each category;
- build and maintain evaluation sets: a regression set, targeted slices and a fresh sample.

## Collecting failures

Sources of failures, roughly from cheapest to most representative:

- **Agent edits and rejections.** Drafts that agents rewrote heavily or discarded.
- **Customer signals.** Reopened tickets, follow-up “that's not what I asked”, low satisfaction scores.
- **Validation logs.** Invalid outputs, invented IDs and abstentions (lessons 8.3, 9.1).
- **Random audits.** A weekly random sample reviewed against a rubric (lesson 10.3), which catches failures that no signal flags.

Signal-based sources are biased toward visible failures. Include a random sample so that quiet errors, plausible but wrong answers that agents accepted, are counted too.

## Earliest broken stage

For each failure, walk the pipeline in order and stop at the first stage where a correct final result became impossible (the decision tree from [lesson 8.3](../08-retrieval-augmented-generation/evidence-and-abstention.md), extended):

| Stage | Question | Example category |
|---|---|---|
| Input | Did we receive and parse the ticket correctly? | Attachment text lost, wrong language detected |
| Routing | Was the ticket in the right workflow? | Security issue handled as billing |
| Documentation | Did the needed information exist? | No policy for the region |
| Retrieval | Did the right passage reach the prompt? | Correct policy ranked 12th |
| Reasoning | Did the model use the evidence correctly? | Misread “unopened”, wrong date arithmetic |
| Format | Was the output valid and usable? | Broken JSON, missing citation |
| Tone and policy | Was the reply appropriate? | Promised compensation agents cannot give |

Assign **one primary category** per failure, the earliest one. Later problems are often consequences: a model that received the wrong policy will also “reason” wrongly, but fixing its reasoning would not help.

## Worked example

Among 40 bad drafts, 25 lacked the right policy, 10 misread available evidence and five broke the format. Fixing formatting alone can directly repair at most five of these failures.

Turn the counts into priorities:

| Category | Count | Max repairable share | Candidate fix | Effort |
|---|---|---|---|---|
| Missing policy in prompt | 25 | 62.5% | Retrieval: filters, chunking, reranker (Chapter 8) | Medium |
| Misread evidence | 10 | 25% | Instructions, examples, stronger model, fine-tuning | Medium–high |
| Format errors | 5 | 12.5% | Constrained decoding, validation and retry (9.1) | Low |

- Format fixes are cheap and worth doing, but they cap out at 5 of 40.
- The largest category is retrieval. Before tuning the prompt or the model, split those 25 further: how many policies *exist* but were not retrieved (retrieval failure), and how many do not exist (documentation gap, owned by the policy team rather than engineering)?
- “Misread evidence” is the only category where fine-tuning (lesson 10.2) is a natural candidate, and only after confirming that the model *had* the right evidence.

### Replaying with perfect evidence

To separate retrieval from reasoning, replay the 25 “missing policy” cases with the correct passage inserted by hand. If most drafts become correct, retrieval was the whole problem. If many are still wrong, those cases also have a reasoning problem hidden behind the retrieval one. This **oracle replay** gives an upper bound on what fixing retrieval alone can achieve.

## How many failures to read

Start with 30–100. Categories stabilize quickly. If the top category is above half after 40 cases, reading 400 will rarely change the priority. Read more when categories are close or when you need per-slice estimates (by language, product or queue).

Keep the labels in a shared table (ticket ID, primary category, notes, fix status). That table is the start of your evaluation datasets.

## Building evaluation datasets

| Dataset | Contents | Purpose | Updated |
|---|---|---|---|
| Regression set | Representative tickets with known-good outputs, including past failures once fixed | Catch regressions before every release | Grows with each fixed failure |
| Targeted slices | Hard categories: regional policies, partial refunds, multilingual, unanswerable | Measure progress on known weaknesses | When a new category appears |
| Fresh sample | Random recent tickets, labeled periodically | Detect drift between the regression set and today's traffic | Monthly or quarterly |

Practices that keep datasets trustworthy:

- **Freeze and version** each dataset. Report results with the dataset version.
- **Keep them separate from prompt examples and training data.** Anything used to build the system must not be used to grade it (Chapter 2's leakage rules apply).
- **Record why each case is there**, for example “added after incident 2026-10-04: AU policy answered with CA text”.
- **Retire cases** whose expected answer changed with policy, and update the expected output with the policy revision.

## In Python

```python
from collections import Counter

STAGES = ["input", "routing", "documentation", "retrieval",
          "reasoning", "format", "tone"]


def earliest_stage(checks):
    """checks: dict stage -> True if that stage was fine for this case."""
    for stage in STAGES:
        if not checks.get(stage, True):
            return stage
    return "no failure found"


cases = (
    [{"retrieval": False, "reasoning": False}] * 25   # wrong policy, so reasoning failed too
    + [{"reasoning": False}] * 10
    + [{"format": False}] * 5
)
counts = Counter(earliest_stage(c) for c in cases)
total = sum(counts.values())
for stage, n in counts.most_common():
    print(f"{stage:<10} {n:>3}  max repairable {n / total:.1%}")
```

Note how the 25 retrieval failures also failed reasoning, yet they are counted once, at the earliest stage.

## Common pitfalls

- **Fixing the most visible failure** rather than the most frequent.
- **Multiple labels per case** without a primary one, which double-counts and blurs priorities.
- **Only reading flagged failures**, which misses quiet errors that agents accepted.
- **Evaluating on cases used to design the fix.** The fix will look better than it is.
- **Stale expected answers** after a policy change, which turns correct behavior into “failures”.

## Key takeaways

- Read failures and assign each to the earliest stage where a correct result became impossible.
- A category's share caps the improvement from fixing it. Prioritize by share, cost and confidence.
- Oracle replay with perfect evidence separates retrieval problems from reasoning problems.
- Maintain a versioned regression set, targeted slices and a fresh sample, kept separate from anything used to build the system.

## Check your understanding

1. How would you replay the same cases with perfect evidence?
2. In the worked example, the team proposes fine-tuning as the next step. What is the maximum share of these failures fine-tuning could fix, and what should come first?
3. Why count each failure at its *earliest* broken stage rather than at every stage that went wrong?
4. Your regression set has not changed in a year and the assistant scores 95% on it, but agents report more problems. What is likely happening?

<details markdown="1">
<summary>Answers</summary>

1. For each case, take the logged prompt, replace the retrieved passages with the correct, human-selected passages (same format, same position and revision metadata), and rerun generation with the same model, prompt version and decoding settings. Compare outputs with the original failures and score them with the same rubric.
2. At most the 10 “misread evidence” cases, **25%**, and only if fine-tuning fixes reasoning. Retrieval (62.5%) should come first, along with the cheap format fixes.
3. Later stages often fail *because* an earlier one did. Counting every stage would overstate the downstream problems and steer effort toward fixes that cannot help until the upstream stage is repaired.
4. Traffic has drifted: new products, policies or customer behaviors are not represented. Label a fresh sample of recent tickets, compare its failure categories with the regression set, and add new slices.

</details>

*Last reviewed: 2026-12-16*

**Next** → [10.2 Fine-tuning and low-rank adaptation](fine-tuning-and-low-rank-adaptation.md)
