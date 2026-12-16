# Chapter 4 — Evaluation and Experiment Design

Select a threshold under a fixed review budget.

## Why this chapter matters

A model does not make decisions. A threshold applied to its scores does. The support desk has a fixed number of reviewers, a real cost for every missed urgent ticket and a limited pool of labeled examples. This chapter shows how to measure a flagger in terms the team experiences, how to turn scores into cost-aware decisions, and how to tell a real improvement from noise.

## What you will be able to do

- Compute precision, recall, F1, precision@k and per-class averages, and pick an operating point.
- Check and fix calibration, and derive a threshold from costs and capacity.
- Organize training, validation and test data, and report uncertainty with bootstrap intervals and paired comparisons.

## Prerequisites

[Lesson 1.2](../01-mathematics-for-ai/conditional-probability.md) on conditional probability, [Chapter 2](../02-data-and-python-workflows/README.md) on honest splits and [Chapter 3](../03-classical-machine-learning/README.md) on baselines and logistic regression.

## Table of contents

### [4.1 Precision and recall](precision-and-recall.md)

Precision asks how many flags were correct. Recall asks how many relevant cases were found. Both depend on the chosen threshold. Covers threshold sweeps, PR curves, precision@k under a review budget, F1 and multi-class averaging.

### [4.2 Calibration and decisions](calibration-and-decisions.md)

A calibrated score of 0.2 means roughly one in five comparable cases is positive. Calibration makes expected costs easier to compare. Covers reliability tables, Brier score, recalibration methods, cost-based thresholds and capacity constraints.

### [4.3 Validation and uncertainty](validation-and-uncertainty.md)

Use validation data to choose a model and reserve a final test for the selected design. Compare candidates on matched examples. Covers cross-validation, standard errors, the clustered bootstrap and McNemar's test.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Precision@k | Fraction of the top-k flagged items that are positive |
| PR curve | Precision against recall across all thresholds |
| F1 | Harmonic mean of precision and recall |
| Calibration | Agreement between predicted probabilities and observed frequencies |
| Brier score | Mean squared error between probabilities and 0/1 outcomes |
| Cost threshold | Flag when p > C_action / C_miss |
| Validation set | Data used to make choices |
| Test set | Data used once to measure the final choice |
| Bootstrap | Resampling with replacement to estimate uncertainty |
| Paired comparison | Comparing two models ticket by ticket on the same data |

## An evaluation report template

When you present a flagger to the team, include:

1. The dataset: time range, number of tickets, positive rate and how labels were assigned.
2. Baselines evaluated on the same data.
3. The chosen threshold and why: costs, capacity or a recall floor.
4. Precision, recall and the expected daily flag count at that threshold.
5. A reliability table or Brier score.
6. Confidence intervals, and per-slice results with counts.
7. Paired disagreements with the current process, with examples.

## Homework

[Practice review](homework/questions.md)

[Back to book](../../README.md)
