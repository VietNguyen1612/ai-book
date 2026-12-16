[Back to chapter](README.md) | [Back to book](../../README.md)

# 8.3 Evidence and abstention

Measure retrieval separately from answer quality. Check whether each factual claim follows from the cited version and whether the evidence covers the question.

Retrieval gives the model relevant text. It does not guarantee that the answer *uses* that text faithfully, or that the text actually answers the question. A support assistant that cites a real policy while stating something the policy does not say is more dangerous than one with no citations at all, because it looks trustworthy. This lesson covers how to check answers against evidence and when the right answer is “I can't answer that from the policy”.

## Learning objectives

After this lesson you can:

- distinguish relevance, sufficiency and faithfulness of evidence;
- write a prompt and output format that make claims checkable;
- design an abstention policy with explicit triggers and hand-offs;
- diagnose a bad answer as missing documentation, a retrieval failure or a generation failure.

## Three questions about evidence

| Question | Name | Failure looks like |
|---|---|---|
| Is the evidence about the right topic? | Relevance | Shipping policy retrieved for a refund question |
| Does the evidence contain enough to answer? | Sufficiency (coverage) | Correct topic, wrong region or missing condition |
| Does every claim in the answer follow from the evidence? | Faithfulness (groundedness) | Answer adds a 60-day window the policy never mentions |

Retrieval metrics (lesson 8.2) measure relevance. Sufficiency and faithfulness need checks on the answer itself.

## Making answers checkable

Ask the model for a structure that exposes its claims:

```
Answer the customer using ONLY the passages below.
For each factual statement, cite the passage ID in brackets, e.g. [refund-policy#3].
If the passages do not contain the information needed, reply with
NEEDS_REVIEW and state what is missing.

Passages:
[refund-policy#3] (rev 2026-09, region CA) Unopened items may be returned within 30 days...
[shipping#1] (rev 2026-05) Standard delivery takes 3–5 business days...

Customer (region AU): Can I return an unopened speaker I bought 3 weeks ago?
```

Then verify in code, before anything reaches a customer:

1. Every cited ID exists in the retrieved set (lesson 9.1 returns to this).
2. Every cited passage has the right revision and passes the metadata filters (region, product, date).
3. Every sentence with a factual claim carries at least one citation.
4. Optionally, a second model call or a trained checker judges whether each claim is **entailed** by its cited passage.

## Worked example

A policy covers returns in Canada. A customer asks about Australia. Even a perfectly quoted Canadian passage leaves the question unanswered. Request the applicable policy or hand the case to a reviewer.

Trace the pipeline:

1. **Retrieval** returns `refund-policy#3 (region CA)` as the top passage. It is highly relevant topically.
2. **Generation** produces: “Yes, unopened items can be returned within 30 days [refund-policy#3].” The citation is real and the quote is accurate.
3. **Sufficiency check.** The customer's region is AU and the passage's region is CA. The evidence does not cover the question, even though every word of the answer is faithful to the passage.
4. **Correct behavior.** Abstain from answering the policy question. Depending on the cause:
   - if an Australian policy exists but was not retrieved, that is a *retrieval failure*: fix the region filter;
   - if no Australian policy exists in the index, that is *missing documentation*: escalate to a human and log the gap for the policy team.

A region filter applied before retrieval (lesson 8.1) would have prevented step 1 entirely. A post-generation check catches what the filters miss.

## Abstention

**Abstention** means declining to answer automatically and routing to a better path. Good triggers are explicit and testable:

| Trigger | Example |
|---|---|
| No passage above a relevance threshold | Top reranker score is below the value tuned on validation data |
| Metadata mismatch | Region, product or effective date does not match the ticket |
| Conflicting passages | Two current revisions state different windows |
| Unsupported claims | The checker finds a sentence without entailing evidence |
| Out-of-scope request | Legal threats, safety issues, account security |

Abstaining is not failing. A good abstention produces something useful: a hand-off to a reviewer with the retrieved passages attached, a clarifying question (“Which country did you order from?”), or a note that documentation is missing.

### Measuring abstention

Build an evaluation set with both **answerable** and **unanswerable** questions, the latter with deliberately missing or mismatched documentation. Then report:

- **answer accuracy** on answerable questions that were answered;
- **coverage**: the share of answerable questions answered rather than abstained;
- **false-answer rate**: the share of unanswerable questions that received an answer anyway.

A system that abstains on everything has a perfect false-answer rate and zero coverage. The threshold trade-off mirrors precision and recall (lesson 4.1).

## Diagnosing bad answers

When an answer is wrong, find the *earliest* stage that failed. This is the habit Chapter 10 builds into a full error analysis.

```
Was the needed information in the corpus?  ── no ──►  missing documentation
            │ yes
Was it in the retrieved candidates?        ── no ──►  retrieval failure
            │ yes
Did it reach the prompt (top k)?           ── no ──►  ranking / budget failure
            │ yes
Did the answer state it faithfully?        ── no ──►  generation failure
            │ yes
Did the answer address the question?       ── no ──►  sufficiency / scope failure
```

To tell missing documentation from a retrieval failure, search the corpus directly, by exact phrase, by a human with the document set, or by listing documents for that region and product. If a human can find the answer and the retriever cannot, retrieval failed. If no one can, the documentation is missing.

## In Python

```python
import re


def check_answer(answer, retrieved, ticket):
    """Return a list of problems; an empty list means the answer can proceed."""
    problems = []
    by_id = {p["id"]: p for p in retrieved}
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
    for s in sentences:
        cites = re.findall(r"\[([^\]]+)\]", s)
        if not cites:
            problems.append(f"uncited claim: {s!r}")
        for c in cites:
            p = by_id.get(c)
            if p is None:
                problems.append(f"citation not in retrieved set: {c}")
            elif p["region"] != ticket["region"]:
                problems.append(f"{c} covers {p['region']}, ticket is {ticket['region']}")
    return problems


retrieved = [{"id": "refund-policy#3", "region": "CA"}]
answer = "Unopened items can be returned within 30 days [refund-policy#3]."
print(check_answer(answer, retrieved, {"region": "AU"}))
print(check_answer("You will get a full refund.", retrieved, {"region": "CA"}))
```

The regular expressions here are deliberately simple. Real claim splitting and entailment checks are harder, but even simple checks catch invented citations and metadata mismatches cheaply.

## Common pitfalls

- **Scoring only fluency or helpfulness.** A confident, polite, unsupported answer scores well with casual reviewers.
- **Treating any citation as grounding.** The cited passage must actually support the claim and apply to this customer.
- **No unanswerable questions in the evaluation set.** You cannot measure abstention if every question has an answer.
- **Abstaining without a hand-off.** Leaving the customer with “I don't know” and no path forward.
- **Fixing generation when retrieval is the problem**, for example rewriting prompts for questions whose evidence never arrived.

## Key takeaways

- Separate relevance (retrieval), sufficiency (coverage) and faithfulness (generation), and measure each.
- Ask for claim-level citations, then verify IDs, metadata and support in code.
- Abstain on explicit, testable triggers, and make every abstention a useful hand-off.
- Diagnose failures at the earliest stage that broke: corpus, retrieval, ranking, generation or scope.

## Check your understanding

1. How would you distinguish missing documentation from a retrieval failure?
2. An answer cites `refund-policy#3` correctly but adds “and you'll receive a prepaid return label”, which the passage does not mention. Which property failed, and which check would catch it?
3. Your system's false-answer rate is 2% and its coverage is 40%. What does that tell you, and what would you try?
4. Write one clarifying question the assistant could ask instead of abstaining on the Australia example.

<details markdown="1">
<summary>Answers</summary>

1. Check whether the information exists in the corpus by searching it directly, by exact phrase or metadata, or by having a human look. If it exists but the retriever's candidates lack it, retrieval failed. If it does not exist, the documentation is missing. Log the two cases separately, because they go to different owners.
2. **Faithfulness**: the claim is not supported by the cited passage. A claim-level entailment check (a model or human judging each sentence against its citation) catches it. A citation-ID check does not.
3. The system rarely answers wrongly, but it abstains on most answerable questions, which is safe and not very useful. Inspect the abstentions: are thresholds too strict, is retrieval missing evidence, or are metadata filters too narrow? Then tune on validation data while watching the false-answer rate.
4. For example: “I can see our Canadian return policy, but your order was placed in Australia. Could you confirm the order number so I can check the Australian terms for you?” The assistant would then route to a reviewer if no Australian policy is found.

</details>

*Last reviewed: 2026-12-16*

**Next** → [Chapter 8 lab](homework/questions.md)
