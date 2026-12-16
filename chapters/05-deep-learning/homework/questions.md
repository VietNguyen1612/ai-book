[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 5 lab — Deep Learning

This lab has a short Python exercise, a shape-and-gradient problem set and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `relu(values)` in [hw_relu.py](hw_relu.py). Apply the rectified linear activation to a list of numbers.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/05-deep-learning/homework/hw_relu.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- Negative values become `0` and positive values pass through unchanged.
- Zero stays zero.
- An empty list returns an empty list.
- Floats work: `relu([-0.5, 1.5])` returns `[0, 1.5]` (or `[0.0, 1.5]`).

### Hints

<details markdown="1">
<summary>Hint</summary>

`max(0, v)` applied to each value in a list comprehension is all you need.

</details>

### Stretch goals

1. Write `relu_grad(values)` returning 1 for positive inputs and 0 otherwise, following the convention from [lesson 5.2](../activations-and-backpropagation.md).
2. Write `leaky_relu(values, slope=0.01)`.
3. Write `active_fraction(values)` returning the share of inputs with a positive output. Use it to report how many units in a layer are “alive” for a batch.

## Shapes and gradients

1. A model maps 512-dimensional ticket embeddings to 128 hidden units, then to 128 more, then to 6 queues. How many parameters does it have?
2. A batch of 64 tickets passes through it. What is the shape after each layer?
3. For z = w x + b with w = −1, b = 2 and h = ReLU(z), compute h and dh/dw at x = 1 and at x = 3.
4. Your loss curve is flat from the first epoch at the value of always predicting the majority queue. List three things to check.

<details markdown="1">
<summary>Answers</summary>

1. 512 × 128 + 128 = 65,664. 128 × 128 + 128 = 16,512. 128 × 6 + 6 = 774. Total **82,950**.
2. `(64, 512) → (64, 128) → (64, 128) → (64, 6)`.
3. At x = 1: z = 1, h = 1 and dh/dw = x × 1 = **1**. At x = 3: z = −1, h = 0 and dh/dw = **0**.
4. Whether the network can overfit one batch, whether the gradient norms are nonzero, whether the learning rate is too low or too high, whether labels align with inputs, whether the optimizer is attached to the model's parameters, and whether the loss receives logits rather than probabilities.

</details>

## Design exercise

Trace a neural classifier from input tensors to parameter updates. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Input.** How a concrete ticket becomes a tensor, and its shape with and without the batch axis.
2. **Architecture.** Layers, activation functions and the parameter count.
3. **One step.** What happens in each of the five training-step stages for a batch containing that ticket.
4. **Stopping.** How you will choose the final checkpoint.
5. **Failure case.** A situation where the loss looks healthy but the classifier is wrong for an important group, for example a language that appears in 2% of the training data.

**Next** → [6.1 Embeddings and similarity](../../06-representation-learning/embeddings-and-similarity.md)
