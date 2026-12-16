# Chapter 3 — Classical Machine Learning

Decide whether a learned routing model earns its extra complexity.

## Why this chapter matters

The support desk already routes tickets with keyword rules. A learned model costs engineering time, monitoring and explanation, and it is only worth that cost if it beats the rules by a margin that matters. This chapter builds the comparison step by step: baselines that set the bar, linear models that turn features into calibrated-looking probabilities, and tree ensembles that capture interactions without hand-built features.

## What you will be able to do

- Build majority-class, rule-based and current-process baselines, and compare them fairly.
- Train and interpret logistic regression in terms of odds and log-odds.
- Explain how decision trees, random forests and gradient boosting work and when to reach for each.

## Prerequisites

[Chapter 1](../01-mathematics-for-ai/README.md) (dot products, conditional probability, gradient descent) and [Chapter 2](../02-data-and-python-workflows/README.md) (labels, features, honest splits).

## Table of contents

### [3.1 Rules and baselines](rules-and-baselines.md)

A baseline sets a measurable target. Compare a majority prediction with a simple keyword rule on the same held-out tickets. Covers why accuracy misleads on imbalanced data and how to report misses and false alarms separately.

### [3.2 Linear and logistic models](linear-and-logistic-models.md)

Linear regression predicts a numeric target such as wait time. Logistic regression passes a weighted sum through a sigmoid to estimate a binary outcome probability. Covers odds, logits, log loss and regularization.

### [3.3 Trees and ensembles](trees-and-ensembles.md)

Decision trees partition examples by asking threshold questions. A second split can give a feature different effects in different branches. Covers Gini impurity, depth and overfitting, random forests and gradient boosting.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Baseline | The simplest reasonable approach, which sets the bar to beat |
| Accuracy | Fraction of correct predictions, which misleads under class imbalance |
| Logit | Log-odds, ln(p / (1 − p)), the linear part of logistic regression |
| Sigmoid | Function mapping a logit to a probability between 0 and 1 |
| Log loss | Training loss that heavily penalizes confident mistakes |
| Regularization | A penalty on weight size that discourages memorization |
| Gini impurity | 1 − Σ pₖ², which measures how mixed a node's classes are |
| Random forest | Average of many randomized trees, which reduces variance |
| Gradient boosting | Sequence of trees, each fitting the previous ensemble's errors |

## Choosing a model family

| Situation | Start with |
|---|---|
| Few labeled examples, need full transparency | Rules, or logistic regression with strong regularization |
| Many sparse text features | Logistic regression (L1 or L2) |
| Mixed numeric and categorical tabular data | Random forest, then gradient boosting |
| Strong interactions between features | Tree ensembles |
| Raw text, images or audio with lots of data | Neural networks ([Chapter 5](../05-deep-learning/README.md)) |

Whatever you pick, score it on the same held-out split as the baselines.

## Homework

[Practice accuracy](homework/questions.md)

[Back to book](../../README.md)
