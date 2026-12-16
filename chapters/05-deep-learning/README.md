# Chapter 5 — Deep Learning

Trace a neural classifier from input tensors to parameter updates.

## Table of contents

### [5.1 Tensors and layers](tensors-and-layers.md)

A batch groups examples along one axis. A dense layer applies the same weight matrix and bias to every row.

### [5.2 Activations and backpropagation](activations-and-backpropagation.md)

Stacked affine layers collapse into one affine transformation. An activation such as ReLU introduces a nonlinear step. Backpropagation combines local derivatives by the chain rule.

### [5.3 Training and regularization](training-and-regularization.md)

Run a forward pass, compute loss, clear old gradients, backpropagate and step the optimizer. Compare validation loss after each epoch in evaluation mode.

## Homework

[Practice relu](homework/questions.md)

[Back to book](../../README.md)
