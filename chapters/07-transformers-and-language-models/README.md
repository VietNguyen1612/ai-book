# Chapter 7 — Transformers and Language Models

Explain how a model generates a response one token at a time.

## Table of contents

### [7.1 Tokenization and context](tokenization-and-context.md)

Tokenizers divide text into units from a vocabulary. The prompt, retrieved passages and generated output compete for space in a shared context window.

### [7.2 Attention and position](attention-and-position.md)

Each attention head compares a query with keys, scales the scores and applies softmax to weight the values. A causal mask prevents access to future tokens.

### [7.3 Pretraining and decoding](pretraining-and-decoding.md)

Next-token training rewards probability assigned to the observed continuation. During generation each selected token becomes part of the next input.

## Homework

[Practice remaining](homework/questions.md)

[Back to book](../../README.md)
