# Chapter 5 — Deep Learning

Trace a neural classifier from input tensors to parameter updates.

## Why this chapter matters

Every modern language model, embedding model and reranker in Parts III and IV is a neural network. You do not need to implement one from scratch to use them, but you do need to read their shapes, understand what training is doing, and recognize when a training run has gone wrong. This chapter builds a queue classifier one layer at a time and follows a single example through the forward pass, the backward pass and the update.

## What you will be able to do

- Predict tensor shapes and count parameters for a stack of dense layers.
- Compute activations and their derivatives, and run backpropagation by hand on a tiny network.
- Write a training loop, read its loss curves and apply early stopping and regularization.

## Prerequisites

[Lesson 1.1](../01-mathematics-for-ai/vectors-and-dot-products.md) on dot products, [lesson 1.3](../01-mathematics-for-ai/gradients-and-learning-rates.md) on gradients and [lesson 3.2](../03-classical-machine-learning/linear-and-logistic-models.md) on logistic regression. The examples are plain Python. PyTorch snippets are shown for reading only.

## Table of contents

### [5.1 Tensors and layers](tensors-and-layers.md)

A batch groups examples along one axis. A dense layer applies the same weight matrix and bias to every row. Covers tensor shapes, matrix multiplication, broadcasting and parameter counting.

### [5.2 Activations and backpropagation](activations-and-backpropagation.md)

Stacked affine layers collapse into one affine transformation. An activation such as ReLU introduces a nonlinear step. Backpropagation combines local derivatives by the chain rule. Covers ReLU, sigmoid, tanh and GELU, a full hand-worked backward pass, and vanishing, exploding and dead gradients.

### [5.3 Training and regularization](training-and-regularization.md)

Run a forward pass, compute loss, clear old gradients, backpropagate and step the optimizer. Compare validation loss after each epoch in evaluation mode. Covers training curves, early stopping, weight decay, dropout, augmentation and the overfit-one-batch check.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Tensor | An n-dimensional array with a named meaning for each axis |
| Batch axis | The first axis, indexing examples processed together |
| Dense layer | Y = X W + b, with d_in × d_out + d_out parameters |
| Broadcasting | Implicitly expanding a smaller tensor to match a larger shape |
| Activation | A nonlinear function applied between layers |
| Backpropagation | The chain rule applied from the loss backward through the network |
| Epoch | One full pass over the training data |
| Early stopping | Ending training when validation stops improving |
| Dropout | Randomly zeroing activations during training to discourage co-adaptation |

## Debugging checklist

When a network will not train, check in this order:

1. Shapes at every layer match your expectations, including the batch axis.
2. Labels line up with inputs: print a few pairs and read them.
3. The network can overfit a single batch.
4. Gradients are nonzero and finite: log their norms.
5. The learning rate is within a sensible range: try a few values a factor of 10 apart.
6. Evaluation runs in evaluation mode.

## Homework

[Practice ReLU](homework/questions.md)

[Back to book](../../README.md)
