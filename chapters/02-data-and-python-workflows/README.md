# Chapter 2 — Data and Python Workflows

Build a dataset that recreates what the router knew at arrival time.

## Table of contents

### [2.1 Labels and observation units](labels-and-observation-units.md)

Choose one row per routing decision. A ticket may have many replies, and splitting replies independently lets the same incident appear on both sides of a test.

### [2.2 Features and preprocessing](features-and-preprocessing.md)

Fit transformations on the training partition. Persist the fitted values alongside the model so prediction uses the same units.

### [2.3 Time splits and leakage](time-splits-and-leakage.md)

Simulate deployment by placing later decisions in the test set. Only use features available at the prediction timestamp.

## Homework

[Practice center](homework/questions.md)

[Back to book](../../README.md)
