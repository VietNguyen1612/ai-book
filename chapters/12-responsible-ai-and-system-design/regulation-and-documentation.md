[Back to chapter](README.md) | [Back to book](../../README.md)

# 12.3 Regulation and documentation

Legal duties depend on what a system is used for, where, and in which role you act. Classify each use before building it, and keep the evidence that your engineering process already produces.

Privacy and fairness (lessons 12.1 and 12.2) are good engineering whether or not a law requires them. Some duties, though, are set by law, and the same support assistant can move from lightly regulated to heavily regulated through one added feature. This lesson shows how to notice that moment. It uses the European Union's AI Act as its main example, because that law is detailed and reaches many companies outside the EU.

This is an engineering introduction, not legal advice. The dates and rules below were checked in December 2026. They have already been changed once by amendment, so confirm them against the current official text, and ask a lawyer about your own case.

## Learning objectives

After this lesson you can:

- explain why obligations attach to a use and a role, not to a model;
- sort a proposed feature into the main categories of the EU AI Act;
- spot the feature changes that should trigger a new legal review;
- map the records from earlier chapters to the documentation a reviewer will ask for.

## Two questions come first

### What is your role?

The AI Act separates several roles. Two matter most here:

- A **provider** develops an AI system, or has one developed, and places it on the market or puts it into service under its own name.
- A **deployer** uses an AI system under its authority in a professional setting.

A company that buys a chatbot and runs it is usually a deployer. A company that builds an assistant on top of someone else's model and offers it under its own name can be the provider of that *system*, even though it did not train the model. Many companies hold both roles for different systems.

### What is the use?

The Act regulates by risk, and the risk comes from the use:

| Category | Examples | Consequence |
|---|---|---|
| **Prohibited** | Inferring employees' emotions at work, with narrow medical and safety exceptions | Must not be done |
| **High-risk** | Recruiting or evaluating workers, credit scoring, access to education or public benefits, and AI in certain regulated products | Extensive duties: risk management, data quality, documentation, logging, human oversight, accuracy |
| **Transparency duties** | Systems that talk directly to people, and systems that generate synthetic content | People must be informed, and generated content must be marked |
| **Everything else** | Ticket routing, spam filtering, internal search | Few duties under this Act, but other laws still apply |

One system can fall into more than one row. Developers of general-purpose models have separate duties of their own.

## The transparency duties

Article 50 is the part most likely to touch a support desk:

- **Talking to an AI.** Systems intended to interact directly with people must be designed so that those people are told they are dealing with an AI, at the latest at the first interaction, unless it is obvious.
- **Marking generated content.** Providers of systems that generate audio, images, video or text must make outputs detectable as AI-generated in a machine-readable way. There are exceptions, for example for standard editing assistance that does not substantially change what the user wrote.
- **Text that informs the public.** AI-generated text published to inform the public on matters of public interest must be disclosed, unless a person reviewed it and someone holds editorial responsibility.

## The timeline

| Applies from | What |
|---|---|
| 2 February 2025 | Prohibited practices, and AI literacy measures for staff |
| 2 August 2025 | Duties for providers of general-purpose AI models |
| 2 August 2026 | Transparency duties (Article 50) and most other rules |
| 2 December 2026 | End of the transition for marking content from generative systems already on the market before 2 August 2026 |
| 2 December 2027 | High-risk uses listed in Annex III, such as employment and credit |
| 2 August 2028 | High-risk AI in products covered by Annex I, such as medical devices and toys |

The last two dates come from an amendment, Regulation (EU) 2026/1744. The original Act, Regulation (EU) 2024/1689, had set them earlier. Keep dates like these in a reviewed document with an owner, not in people's memory.

## Other rules still apply

- **Data protection.** Under the GDPR you need a lawful basis for processing, and people have rights over decisions based *solely* on automated processing that have legal or similarly significant effects. A draft that a person really reviews is different from an automatic refusal. A rubber stamp (lesson 12.2) may not count as review.
- **Consumer law.** You are generally responsible for what your assistant tells customers. In *Moffatt v. Air Canada* (2024), a Canadian tribunal held the airline liable after its website chatbot gave a customer wrong information about a refund. That is the legal side of faithfulness and abstention (lesson 8.3).
- **Sector and local rules.** Finance, health, telecoms and employment have their own. Other countries and individual states have AI laws of their own.
- **Voluntary frameworks.** The NIST AI Risk Management Framework (govern, map, measure, manage) and the ISO/IEC 42001 management standard do not replace the law, but customers often ask for them, and they give you a ready-made structure.

## You already produce most of the evidence

| A reviewer asks | What this book had you create |
|---|---|
| What is it for, and what is it *not* for? | The problem statement and scope in the design review (12.4) |
| What data was used, and with what rights? | Observation units, label definitions and lineage (2.1, 12.1) |
| How well does it work, and for whom? | Metrics with intervals and per-group results (4.3, 12.2) |
| What can go wrong, and what did you do about it? | Error analysis, failure budgets and injection tests (10.1, 12.4, 9.5) |
| How do people oversee it? | Review design and seeded checks (12.2) |
| Can you reconstruct a decision? | Request logs with release IDs (11.2) |
| How do you notice problems? | Monitoring and rollback triggers (11.3, 11.2) |

What is usually missing is a single **system record** that ties these together: purpose, owner, role, classification with the reasoning and date, links to the evidence, and the date of the next review. One page is enough to start.

### When to classify again

Review the classification when any of these changes: the **purpose**, the **people affected**, the **country**, the **level of autonomy** (for example, from draft to automatic sending), or the **data** used. A model upgrade alone rarely changes the category, but it does change the evidence.

## Worked example

A support assistant drafts replies for agents. Product managers propose four additions. One adds a disclosure, two move into the high-risk area, and one is prohibited for the people it targets.

The current system drafts text that an agent edits and sends. It is not one of the listed high-risk uses, and the customer corresponds with a person.

| Proposal | What changes | First-pass result |
|---|---|---|
| **A.** Let the assistant chat with customers directly | People now interact with an AI | Transparency duty: tell them at the start |
| **B.** Score agents' performance from their conversations | The system now evaluates workers | Employment is a high-risk area, so stop and get a legal review |
| **C.** Decide who may pay in instalments | The system now assesses creditworthiness | Credit scoring is a high-risk area, so stop and get a legal review |
| **D.** Detect agents' emotions from their voice | Emotion inference at work | Prohibited apart from narrow exceptions, so do not build it |

Three lessons follow:

1. **The model did not change.** All four proposals could use the model already in production. The use changed.
2. **B and D look like small analytics features.** They would arrive as dashboard requests, not as “new AI systems”, so the check must be part of ordinary feature planning.
3. **Uncertain cases go to a person.** The table is a filter for deciding what needs review. It does not decide what is legal.

## In Python

```python
from datetime import date

FLAGS = [
    ("infers_worker_emotion", "stop: likely prohibited"),
    ("evaluates_workers", "legal review: possible high-risk (employment)"),
    ("assesses_credit", "legal review: possible high-risk (essential services)"),
    ("talks_to_people", "disclose: tell people they are talking to an AI"),
    ("generates_content", "check: marking duty for generated content"),
]


def screen(feature):
    """A checklist that decides who must look at a feature. It is not a legal ruling."""
    return [advice for key, advice in FLAGS if feature.get(key)] or ["record the reasoning"]


print(screen({"talks_to_people": True, "generates_content": True}))
print(screen({"evaluates_workers": True}))
print(screen({}))  # ['record the reasoning']

# EU AI Act dates as checked in December 2026. Confirm them before use.
TIMELINE = [
    (date(2025, 2, 2), "prohibitions"),
    (date(2025, 8, 2), "general-purpose models"),
    (date(2026, 8, 2), "transparency"),
    (date(2027, 12, 2), "high-risk, Annex III"),
    (date(2028, 8, 2), "high-risk, Annex I products"),
]


def in_force(on):
    return [name for start, name in TIMELINE if start <= on]


print(in_force(date(2026, 12, 24)))  # ['prohibitions', 'general-purpose models', 'transparency']


def needs_reclassification(old, new):
    watched = ("purpose", "people_affected", "country", "autonomy", "data")
    return [k for k in watched if old.get(k) != new.get(k)]


v1 = {"purpose": "draft replies", "autonomy": "agent sends", "country": "EU", "model": "m1"}
v2 = {**v1, "autonomy": "sends automatically", "model": "m2"}
print(needs_reclassification(v1, v2))  # ['autonomy']
```

## Common pitfalls

- **Classifying the model instead of the use.** “It's only a language model” answers nothing.
- **Assuming that a vendor's compliance covers yours.** Deployers have duties too, and adding your own product around a model can make you a provider.
- **Checking once at launch.** Categories change when features do.
- **Relying on a remembered deadline.** The high-risk dates moved in 2026.
- **Writing documentation at the end**, when nobody remembers why a decision was made.
- **Treating legal compliance as proof of quality.** A lawful assistant can still give wrong answers.

## Key takeaways

- Obligations follow the use and your role, not the model.
- In the EU AI Act, support chat mainly meets transparency duties, while evaluating workers or assessing credit is high-risk.
- Data protection and consumer law apply whatever the AI category is.
- Keep one system record that links to the evidence you already produce, and classify again when purpose, people, country, autonomy or data change.

## Check your understanding

1. Your company adds its own prompts, retrieval and brand to a hosted model and sells the result to other shops. Which role might it have for that system, and why?
2. The assistant moves from “agent sends every draft” to “sends automatically when confidence is high”. Name two things to review.
3. Why does a support assistant that ranks agents by how fast they resolve tickets need more scrutiny than one that ranks tickets by urgency?
4. A chatbot promises a refund that the policy does not allow. Is “the AI said it” a good defence? Which engineering controls reduce this risk?
5. Which records from earlier chapters would help answer “how do you know it works for customers who write in French?”

<details markdown="1">
<summary>Answers</summary>

1. It may be the **provider** of the system, because it had the system developed and offers it under its own name, even though another company trained the model. The model's developer has separate duties. Confirm with a lawyer.
2. Customers now interact with an AI directly, so the disclosure duty needs review. The oversight and data protection analysis also changes, because a person no longer checks every reply, especially if any reply refuses something important to the customer.
3. Ranking agents evaluates workers and can affect their employment, which is one of the listed high-risk areas. Ranking tickets orders work and does not assess a person.
4. No. In *Moffatt v. Air Canada* the company was held responsible for its chatbot's statement. Grounding in the current policy, citation checks, abstention (Chapter 8) and approval for commitments (lesson 9.5) reduce the risk.
5. Per-language error rates with denominators and intervals (12.2), the evaluation set's language mix (10.1), and monitoring by segment (11.3).

</details>

*Last reviewed: 2026-12-24*

**Next** → [12.4 Capstone design review](capstone-design-review.md)
