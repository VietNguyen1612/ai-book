[Back to chapter](README.md) | [Back to book](../../README.md)

# 5.1 Tensors and layers

A batch groups examples along one axis. A dense layer applies the same weight matrix and bias to every row.

Neural networks look intimidating mainly because of their notation. Underneath, a layer is the logistic-regression formula from [lesson 3.2](../03-classical-machine-learning/linear-and-logistic-models.md), computed for several outputs at once and for many examples at once. This lesson is about **shapes**: reading them, predicting them and counting the parameters they imply. Most deep-learning bugs show up first as a shape that is not what you expected.

## Learning objectives

After this lesson you can:

- describe a tensor by its rank, shape and the meaning of each axis;
- compute the output shape of a dense layer applied to a batch;
- count the parameters of a layer and of a small network;
- explain broadcasting and how it applies a bias to every row.

## Tensors

A **tensor** is an n-dimensional array of numbers. Its **shape** lists the size of each axis:

| Rank | Example | Shape | Meaning of axes |
|---|---|---|---|
| 0 | a loss value | `()` | — |
| 1 | one ticket's features | `(8,)` | feature |
| 2 | a batch of tickets | `(32, 8)` | example, feature |
| 3 | a batch of token embeddings | `(32, 128, 64)` | example, token position, embedding dimension |

By convention the first axis is the **batch** axis. Training processes many examples at once because modern hardware is far faster at one big matrix multiplication than at many small ones, and because averaging gradients over a batch reduces noise.

Always know what each axis means. A tensor of shape `(32, 8)` and one of shape `(8, 32)` hold the same number of values, and transposing one into the other by mistake can still produce a result of a valid shape.

## Dense layers

A **dense** (fully connected, linear) layer maps each input vector of size d_in to an output vector of size d_out:

```
Y = X W + b
X: (batch, d_in)   W: (d_in, d_out)   b: (d_out,)   Y: (batch, d_out)
```

Each output column j is a dot product of the input row with column j of W, plus bias bⱼ. That is exactly one logistic-regression logit per output. A dense layer with d_out = 4 computes four different weighted sums of the same features at once.

### Broadcasting the bias

X W has shape `(batch, d_out)` and b has shape `(d_out,)`. **Broadcasting** treats b as if it were copied onto every row, so the same bias is added to every example. Broadcasting aligns shapes from the right: `(32, 4) + (4,)` works, `(32, 4) + (32,)` does not (and `(32, 4) + (32, 1)` adds one value per *row*, which is a different and often unintended operation).

## Worked example

Multiplying a 32 by 8 input by an 8 by 4 matrix produces 32 rows of four logits. The layer learns 32 weights and four biases. Doubling batch size doubles output rows while keeping 36 parameters.

Step by step:

1. **Input.** 32 tickets, each with 8 features (word counts, product indicators, scaled numbers), so X has shape `(32, 8)`.
2. **Weights.** Four queues, so W has shape `(8, 4)`, which is 8 × 4 = **32** weights, and b has shape `(4,)`, which is **4** biases.
3. **Output.** `(32, 8) @ (8, 4)` gives `(32, 4)`: one row per ticket and one logit per queue. The inner dimensions (8 and 8) must match and disappear.
4. **Batch size 64.** X becomes `(64, 8)` and Y becomes `(64, 4)`. The parameters are still 36. **Parameters depend on the feature and output sizes, never on the batch size.**
5. **From logits to probabilities.** Applying softmax across each row turns four logits into four probabilities that sum to 1 (lesson 7.2 works through softmax by hand).

## Stacking layers

A small network might map 8 features to 16 hidden units, then 16 hidden units to 4 queues:

| Layer | Weight shape | Weights | Biases | Total |
|---|---|---|---|---|
| Hidden | (8, 16) | 128 | 16 | 144 |
| Output | (16, 4) | 64 | 4 | 68 |
| **Network** | | | | **212** |

The general formula for a dense layer is **d_in × d_out + d_out**. Large language models are mostly stacks of dense layers with d_in and d_out in the thousands, which is how parameter counts reach billions.

Stacking two dense layers *without* anything in between is pointless: X W₁ W₂ = X (W₁ W₂), a single dense layer in disguise. Lesson 5.2 explains how activation functions break that collapse.

## In Python

```python
def matmul(X, W):
    rows, inner, cols = len(X), len(W), len(W[0])
    assert all(len(r) == inner for r in X), "inner dimensions must match"
    return [[sum(X[i][k] * W[k][j] for k in range(inner)) for j in range(cols)]
            for i in range(rows)]


def dense(X, W, b):
    return [[v + bj for v, bj in zip(row, b)] for row in matmul(X, W)]


def dense_params(d_in, d_out):
    return d_in * d_out + d_out


X = [[2, 1], [0, 3]]           # 2 tickets, 2 features
W = [[3, -1, 0], [-1, 4, 1]]   # 2 features -> 3 queues
b = [0.5, 0.0, -0.5]
print(dense(X, W, b))           # [[5.5, 2.0, 0.5], [-2.5, 12.0, 2.5]]
print(dense_params(8, 4))       # 36
print(dense_params(8, 16) + dense_params(16, 4))  # 212
```

In PyTorch the same layer is `torch.nn.Linear(8, 4)`. Note that PyTorch stores its weight as `(d_out, d_in)` and computes `X @ W.T + b`. The shapes are transposed in storage, but the arithmetic is the same.

## Common pitfalls

- **Transposed weights.** Loading a `(d_out, d_in)` matrix where `(d_in, d_out)` is expected. If the two sizes happen to be equal, nothing errors and the results are wrong.
- **Accidental broadcasting.** Adding a `(batch, 1)` tensor to a `(batch, d)` tensor silently expands it. Check shapes after every operation while debugging.
- **Forgetting the batch axis.** Passing a single example of shape `(8,)` where `(1, 8)` is expected. Most libraries need an explicit batch dimension.
- **Counting parameters with the batch size.** Memory for *activations* grows with batch size, but parameters do not.

## Key takeaways

- A tensor is an array with a shape. Name every axis, starting with the batch axis.
- A dense layer computes X W + b: `(batch, d_in) → (batch, d_out)` with d_in × d_out + d_out parameters.
- Broadcasting adds the bias to every row. It can also silently hide shape bugs.
- Stacked dense layers without nonlinearities collapse into one.

## Check your understanding

1. How many parameters are needed for six queues?
2. A batch of shape `(16, 300)` passes through `Linear(300, 64)` and then `Linear(64, 6)`. What are the intermediate and final shapes, and how many parameters are there in total?
3. Why does doubling the batch size increase memory use during training even though the parameters are unchanged?
4. What goes wrong if you add a bias of shape `(32,)` to an output of shape `(32, 32)`?

<details markdown="1">
<summary>Answers</summary>

1. With 8 input features: 8 × 6 + 6 = **54**.
2. `(16, 300) → (16, 64) → (16, 6)`. Parameters: 300 × 64 + 64 = 19,264 and 64 × 6 + 6 = 390, for **19,654** in total.
3. The intermediate activations (one row per example per layer) must be stored for backpropagation, and they scale with batch size.
4. Broadcasting aligns from the right, so the 32 values are added per *column*. That happens to be the correct behavior for a bias, but only because the batch size equals d_out. If you meant one value per example, you needed shape `(32, 1)`. Square shapes hide this kind of bug, so avoid equal sizes when writing tests.

</details>

*Last reviewed: 2026-12-16*

**Next** → [5.2 Activations and backpropagation](activations-and-backpropagation.md)
