# Chapter 1 — Mathematics for AI

Score a support ticket against a queue and explain what the score means.

## Why this chapter matters

Every system in this book, from a keyword router to a retrieval-augmented assistant, reduces to three mathematical moves. It represents inputs as numbers, reasons about uncertain outcomes and adjusts parameters to reduce error. This chapter teaches those moves with numbers small enough to check by hand. You will not need calculus beyond one derivative or linear algebra beyond a weighted sum, but you will need to be precise about what each number means.

## What you will be able to do

- Encode a ticket as a feature vector and score it against queue weights.
- Distinguish “how many urgent tickets did we catch?” from “how many flags were right?” and compute both.
- Run gradient descent by hand and diagnose a bad learning rate from a loss curve.

## Prerequisites

Comfort with Python lists, loops and functions, and with high-school algebra (fractions, squares and square roots). No libraries are required. Every example runs with the standard library.

## Table of contents

### [1.1 Vectors and dot products](vectors-and-dot-products.md)

Represent a ticket by counts of refund and crash terms. A dot product multiplies each count by its corresponding weight and sums the results. Covers the geometric view, cosine similarity, length bias and the empty-ticket edge case.

### [1.2 Conditional probability](conditional-probability.md)

A useful question for a reviewer is how often a flagged ticket really is urgent. Conditioning restricts the denominator to tickets that received the flag. Covers confusion tables, Bayes' rule and why rare classes produce noisy alert queues.

### [1.3 Gradients and learning rates](gradients-and-learning-rates.md)

A derivative gives the local slope of a loss. Gradient descent subtracts a fraction of that slope from the current parameter. Covers squared-error loss, the update rule, and learning rates that are too small, too large or divergent.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Vector | An ordered list of numbers following a fixed feature schema |
| Dot product | Sum of element-wise products, a weighted vote |
| Cosine similarity | Dot product of unit vectors, which compares direction only |
| Conditional probability | P(A \| B), the fraction of B-cases that are also A-cases |
| Precision / recall | P(positive \| flagged) and P(flagged \| positive) |
| Base rate | How common the positive class is before any evidence |
| Loss | A single number measuring how wrong the parameters are |
| Gradient | Vector of partial derivatives of the loss, pointing uphill |
| Learning rate | Fraction of the gradient subtracted at each step |

## How the chapter fits the story

The support desk starts with a hand-written scoring rule: count billing words, count crash words, weigh them and pick the highest queue. Lesson 1.1 formalizes that rule. Lesson 1.2 asks whether its flags can be trusted. Lesson 1.3 shows how the weights could be learned from data instead of guessed, which sets up Chapter 3.

## Homework

[Practice dot product](homework/questions.md)

[Back to book](../../README.md)
