# Chapter 12 — Responsible AI and System Design

Decide whether the assistant is ready for a limited release.

## Why this chapter matters

A system can be accurate, fast and well-monitored and still be unfit to release, because it leaks customer data into logs nobody cleans, serves one language group far worse than others, or relies on reviewers who stopped reading drafts weeks ago. Responsible AI is not a separate checklist added at the end. It is the set of questions that decide whether the whole system deserves trust. This chapter covers data boundaries, fairness, oversight and regulation, then brings every chapter together in a design review and release decision.

## What you will be able to do

- Map data flows, minimize personal data, and make deletions reach every derived copy.
- Measure quality across groups with denominators and intervals, and design oversight that measurably works.
- Classify a use under rules such as the EU AI Act, and keep the evidence a reviewer will ask for.
- Run a design review and write a release decision with failure budgets, rollback triggers and an owner.

## Prerequisites

The whole book, especially [Chapter 4](../04-evaluation-and-experiment-design/README.md) (evaluation and uncertainty), [Chapter 9](../09-ai-applications-and-agents/README.md) (application boundaries) and [Chapter 11](../11-inference-and-mlops/README.md) (versioning and monitoring).

## Table of contents

### [12.1 Privacy and data boundaries](privacy-and-data-boundaries.md)

Trace which fields travel through the application, model, logs and review queue. Remove unnecessary fields before persistence and define how updates propagate. Covers data-flow maps, minimization, pseudonymization, deletion through source IDs, prompt injection and memorization.

### [12.2 Fairness and oversight](fairness-and-oversight.md)

Measure service quality across meaningful user groups. Include denominators and explain the consequence of each error to the people affected. Covers group selection, intervals for small samples, fairness criteria, automation bias and seeded checks.

### [12.3 Regulation and documentation](regulation-and-documentation.md)

Legal duties depend on what a system is used for, where, and in which role you act. Covers provider and deployer roles, the risk categories and timeline of the EU AI Act, data protection and consumer law, the system record and when to classify again.

### [12.4 Capstone design review](capstone-design-review.md)

Design a workflow from ticket arrival to a reviewer-approved draft. Specify a baseline, failure budget, release criteria and rollback owner. Covers the end-to-end design, the review checklist, net-value calculation and the one-page release decision.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Data minimization | Collecting and keeping only the data each step needs |
| Pseudonymization | Replacing identifiers with stable tokens, with the mapping kept separately |
| Lineage | Record of which sources each derived dataset or model used |
| Prompt injection | Untrusted text attempting to act as instructions to the model |
| Disparity | A difference in error rates between groups |
| Wilson interval | A confidence interval for a proportion that behaves well for small n |
| Automation bias | Tendency to accept automated suggestions without scrutiny |
| Seeded check | A deliberately flawed item used to measure reviewer attention |
| Provider / deployer | Who offers an AI system under its own name / who uses it professionally |
| High-risk use | A use that the EU AI Act subjects to extensive duties, such as evaluating workers |
| System record | One page linking purpose, role, classification, evidence and owner |
| Failure budget | Maximum acceptable rate of a serious failure, set in advance |
| Rollback trigger | A condition that reverts a release immediately |

## The book in one design

| Part | Contribution to the assistant |
|---|---|
| I Foundations | Scores, probabilities, gradients and honest datasets |
| II Training and evaluating | Baselines, models, thresholds and uncertainty |
| III Representations and language | Embeddings, attention, tokens and decoding |
| IV Building applications | Retrieval with citations, validated outputs, bounded tools and loops |
| V Production and responsibility | Adaptation, evaluation, operations, privacy, fairness, regulation and the release decision |

## Homework

[Practice net seconds](homework/questions.md)

[Back to book](../../README.md)
