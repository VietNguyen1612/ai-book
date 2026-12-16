# Chapter 2 — Data and Python Workflows

Build a dataset that recreates what the router knew at arrival time.

## Why this chapter matters

Most failed AI projects do not fail because of the algorithm. They fail because the dataset answered a different question than the one the product asked, or because the test set quietly contained the answers. This chapter turns the support desk's raw ticket export into a training set you can trust. Each row is one routing decision, each label follows a written definition, the features use only what was known at arrival, and the split rehearses deployment.

## What you will be able to do

- Choose the observation unit and label definition for a prediction task.
- Build preprocessing that is fitted on training data and reused unchanged at serving time.
- Design temporal and grouped splits, and audit features for leakage.

## Prerequisites

[Chapter 1](../01-mathematics-for-ai/README.md), especially vectors and gradient descent. Familiarity with Python dictionaries and list comprehensions. The examples use only the standard library. Notes mention the pandas and scikit-learn equivalents.

## Table of contents

### [2.1 Labels and observation units](labels-and-observation-units.md)

Choose one row per routing decision. A ticket may have many replies, and splitting replies independently lets the same incident appear on both sides of a test. Covers label definitions, tie-breaking rules and inter-annotator agreement.

### [2.2 Features and preprocessing](features-and-preprocessing.md)

Fit transformations on the training partition. Persist the fitted values alongside the model so prediction uses the same units. Covers scaling, skew, missing values, one-hot encoding, unseen categories and training–serving skew.

### [2.3 Time splits and leakage](time-splits-and-leakage.md)

Simulate deployment by placing later decisions in the test set. Only use features available at the prediction timestamp. Covers random, grouped and temporal splits, point-in-time features and a leakage audit.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Observation unit | What one row describes, ideally one model decision |
| Label | The answer the model should reproduce, defined in writing |
| Inter-annotator agreement | How often independent reviewers assign the same label |
| Fit / transform | Learn preprocessing parameters, then apply them unchanged |
| Training–serving skew | Features computed differently in training and production |
| Leakage | Information unavailable at prediction time reaching the model |
| Point-in-time feature | A value reconstructed as of the prediction timestamp |
| Temporal split | Train on earlier data and evaluate on later data |

## A dataset checklist

Before training anything, you should be able to answer each question in one sentence:

1. What decision does one row represent, and when is it made?
2. What is the label, who assigned it, and how are ambiguous cases handled?
3. For every feature, when does its value become known?
4. Which rows share a ticket, incident or customer, and are they on the same side of every split?
5. Where are the fitted preprocessing parameters stored, and does the serving code load them?

## Homework

[Practice center](homework/questions.md)

[Back to book](../../README.md)
