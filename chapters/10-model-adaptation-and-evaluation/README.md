# Chapter 10 — Model Adaptation and Evaluation

Choose between improving retrieval, changing instructions and training a model.

## Why this chapter matters

The assistant works, but not well enough. There are three broad levers: change what the model sees (retrieval), change what it is told (instructions and examples), or change the model (fine-tuning). Each costs different amounts and fixes different failures. Choosing well requires knowing *which* failures you have, and evaluating changes in a way you can trust when there is no single correct answer. This chapter connects error analysis, adaptation and evaluation into one improvement loop.

## What you will be able to do

- Categorize failures by the earliest broken stage, estimate the payoff of each fix, and build versioned evaluation datasets.
- Decide when fine-tuning is appropriate, prepare SFT data, and compute the savings of LoRA adapters.
- Combine deterministic checks, rubric-based human review and validated model judges.

## Prerequisites

[Chapter 8](../08-retrieval-augmented-generation/README.md) on retrieval and abstention, [Chapter 9](../09-ai-applications-and-agents/README.md) on prompts and structured outputs, [lesson 5.3](../05-deep-learning/training-and-regularization.md) on training and early stopping, and [lesson 2.1](../02-data-and-python-workflows/labels-and-observation-units.md) on label agreement.

## Table of contents

### [10.1 Error analysis and datasets](error-analysis-and-datasets.md)

Classify failures by the earliest step where a correct result became impossible. Use this breakdown to prioritize experiments. Covers failure sources, stage categories, oracle replay and regression, slice and fresh-sample datasets.

### [10.2 Fine-tuning and low-rank adaptation](fine-tuning-and-low-rank-adaptation.md)

Supervised fine-tuning teaches behavior from curated input and output pairs. Low-rank adaptation models a weight update as a product of two smaller trainable matrices. Covers when to fine-tune, SFT data preparation, LoRA arithmetic, overfitting and forgetting.

### [10.3 Human and automated evaluation](human-and-automated-evaluation.md)

Use deterministic checks for measurable constraints and a written rubric for judgment. Randomize candidate order and compare reviewers on a shared sample. Covers rubrics with gates, pairwise comparison, kappa and validating model judges.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Error analysis | Reading and categorizing failures to prioritize fixes |
| Earliest broken stage | The first pipeline step after which success was impossible |
| Oracle replay | Rerunning cases with perfect evidence to bound a fix's impact |
| Regression set | Frozen, versioned cases run before every release |
| SFT | Supervised fine-tuning on input and desired-output pairs |
| LoRA | Low-rank adapter: a trainable B A added to frozen weights |
| Catastrophic forgetting | Losing earlier abilities after narrow fine-tuning |
| Rubric | Criteria with anchored levels for human or model judgment |
| Position bias | Preference for a candidate because of where it appears |
| LLM-as-judge | A model applying a rubric, which must be validated against humans |

## The improvement loop

1. Sample failures (signals plus a random audit) and categorize them by earliest broken stage.
2. Pick the category with the best payoff for its cost, and confirm with an oracle replay where possible.
3. Make one change: retrieval, instructions, or model.
4. Evaluate on the regression set and targeted slices with deterministic checks, a validated judge and human review of a sample.
5. Ship if it improves the target without regressions, add the fixed failures to the regression set, and repeat.

## Homework

[Practice adapter size](homework/questions.md)

[Back to book](../../README.md)
