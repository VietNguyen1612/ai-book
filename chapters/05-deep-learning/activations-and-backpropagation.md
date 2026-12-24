[Back to chapter](README.md) | [Back to book](../../README.md)

# 5.2 Activations and backpropagation

Stacked affine layers collapse into one affine transformation. An activation such as ReLU introduces a nonlinear step. Backpropagation combines local derivatives by the chain rule.

[Lesson 5.1](tensors-and-layers.md) ended with a puzzle: two dense layers in a row are equivalent to one. Activation functions solve the puzzle and give networks their expressive power. Backpropagation then answers the practical question of how to compute the gradient of the loss with respect to every weight in a deep stack without deriving a formula by hand.

## Learning objectives

After this lesson you can:

- explain why nonlinear activations are necessary;
- compute ReLU, sigmoid and tanh and their derivatives;
- trace a forward and backward pass through a two-layer network by hand;
- recognize vanishing gradients and dead ReLU units.

## Why activations

An **affine** function has the form x W + b. Composing two of them gives another:

```
(x W₁ + b₁) W₂ + b₂ = x (W₁W₂) + (b₁W₂ + b₂)
```

However many such layers you stack, the network can only draw straight decision boundaries, like logistic regression. Inserting a nonlinear function between layers breaks this collapse. With enough hidden units, a two-layer network with a nonlinearity can approximate any reasonable function. Depth makes many functions far cheaper to represent.

## Common activations

| Name | Formula | Range | Derivative | Notes |
|---|---|---|---|---|
| ReLU | max(0, z) | [0, ∞) | 1 if z > 0, else 0 | Default for hidden layers. Cheap, and does not saturate for positive z |
| Sigmoid | 1 / (1 + e^(−z)) | (0, 1) | σ(z)(1 − σ(z)) | Output layer for yes/no. Saturates at both ends |
| Tanh | (e^z − e^(−z)) / (e^z + e^(−z)) | (−1, 1) | 1 − tanh²(z) | Zero-centred, but also saturates |
| GELU | z · Φ(z) | ≈ (−0.17, ∞) | smooth | Used in transformers. A smooth relative of ReLU |

ReLU's derivative at exactly z = 0 is undefined. Libraries pick 0 by convention, which is what this book uses.

## Backpropagation

A network is a chain of simple operations: multiply, add, activate, compute loss. The **chain rule** says the derivative of a composition is the product of the local derivatives along the chain:

```
dL/dw = dL/dŷ · dŷ/dh · dh/dz · dz/dw
```

**Backpropagation** computes these products efficiently. It runs a **forward pass** that stores every intermediate value, then a **backward pass** from the loss toward the inputs. At each operation it multiplies the incoming gradient by the operation's local derivative and passes the result on. Each weight's gradient is computed once, reusing the shared upstream products, so the backward pass costs roughly as much as the forward pass.

## Worked example

For y = ReLU(2x − 1), x = 2 gives y = 3 and derivative 2. At x = 0 the derivative is zero, so this example sends no gradient through the inactive unit.

Breaking it into steps: z = 2x − 1, then y = ReLU(z).

- **x = 2.** z = 3 > 0, so y = 3. dy/dz = 1 and dz/dx = 2, so dy/dx = **2**.
- **x = 0.** z = −1 < 0, so y = 0. dy/dz = 0, so dy/dx = **0**. Any loss computed downstream cannot change the weight 2 or the bias −1 through this example, because the unit is “off”.

### A full forward and backward pass

Extend the unit into a tiny regression network with one hidden unit:

```
z = w₁x + b₁      h = ReLU(z)      ŷ = w₂h      L = (ŷ − y)²
```

with w₁ = 2, b₁ = −1, w₂ = 0.5, input x = 2 and target y = 2.

**Forward pass**

| Quantity | Value |
|---|---|
| z = 2 × 2 − 1 | 3 |
| h = ReLU(3) | 3 |
| ŷ = 0.5 × 3 | 1.5 |
| L = (1.5 − 2)² | 0.25 |

**Backward pass**

| Gradient | Local rule | Value |
|---|---|---|
| dL/dŷ | 2(ŷ − y) | −1 |
| dL/dw₂ | dL/dŷ × h | −3 |
| dL/dh | dL/dŷ × w₂ | −0.5 |
| dL/dz | dL/dh × ReLU′(3) = × 1 | −0.5 |
| dL/dw₁ | dL/dz × x | −1 |
| dL/db₁ | dL/dz × 1 | −0.5 |

All gradients are negative, so gradient descent *increases* every parameter, pushing ŷ up toward the target of 2. With learning rate 0.1, w₂ becomes 0.8, w₁ becomes 2.1 and b₁ becomes −0.95. The next forward pass gives z = 3.25, h = 3.25 and ŷ = 2.6. That overshoots the target, so the loss rises to 0.36. The step was too large. Recall lesson 1.3: the learning rate must suit the curvature.

## Gradient problems

### Vanishing gradients

The sigmoid's derivative is at most 0.25. Through ten sigmoid layers, gradients can shrink by 0.25¹⁰ ≈ 10⁻⁶, so early layers barely learn. ReLU (derivative 1 when active), careful initialization, normalization layers and residual connections (adding a layer's input to its output, see lesson 7.4) all keep gradients flowing in deep networks.

### Exploding gradients

The opposite problem: products of large local derivatives grow without bound and the loss becomes `NaN`. **Gradient clipping**, which rescales the gradient vector when its norm exceeds a limit, is a standard guard.

### Dead ReLU units

If a unit's pre-activation is negative for *every* training example, its gradient is always zero and it never recovers. This often follows a large learning-rate step that pushed its bias far negative. Monitoring the fraction of active units per layer reveals it. Leaky ReLU (a small slope such as 0.01 for z < 0) is one remedy.

## In Python

```python
def relu(z):
    return max(0.0, z)


def relu_grad(z):
    return 1.0 if z > 0 else 0.0


def forward_backward(x, y, w1, b1, w2):
    z = w1 * x + b1
    h = relu(z)
    y_hat = w2 * h
    loss = (y_hat - y) ** 2
    d_yhat = 2 * (y_hat - y)
    d_w2 = d_yhat * h
    d_z = d_yhat * w2 * relu_grad(z)
    return loss, {"w1": d_z * x, "b1": d_z, "w2": d_w2}


loss, grads = forward_backward(x=2, y=2, w1=2, b1=-1, w2=0.5)
print(loss, grads)  # 0.25 {'w1': -1.0, 'b1': -0.5, 'w2': -3.0}

# Check one gradient numerically with a finite difference.
eps = 1e-6
plus, _ = forward_backward(2, 2, 2 + eps, -1, 0.5)
minus, _ = forward_backward(2, 2, 2 - eps, -1, 0.5)
print(round((plus - minus) / (2 * eps), 4))  # -1.0, matches grads['w1']
```

The finite-difference check is how library authors test backward passes. In practice, frameworks use **automatic differentiation**: PyTorch records each operation during the forward pass and `loss.backward()` runs exactly the table above, for millions of parameters.

## Common pitfalls

- **No activation between layers.** The network silently reduces to a linear model.
- **Sigmoid in deep hidden layers.** Gradients vanish. Use ReLU-family activations inside and sigmoid or softmax only at the output.
- **Learning-rate-induced dead units.** A loss that plateaus early with many zero activations points to this.
- **Applying softmax twice.** Many loss functions (such as PyTorch's `CrossEntropyLoss`) expect raw logits and apply softmax internally.

## Key takeaways

- Without nonlinear activations, any stack of dense layers equals one dense layer.
- ReLU is the default hidden activation. Sigmoid and softmax belong at the output.
- Backpropagation applies the chain rule from the loss backward, reusing stored forward values.
- Watch for vanishing, exploding and dead gradients, and use a finite-difference check when in doubt.

## Check your understanding

1. What fraction of a batch activates this unit for inputs −1, 0, 1 and 2?
2. In the two-layer example, what would dL/dw₁ be if b₁ were −5 instead of −1?
3. Why is the sigmoid derivative at most 0.25, and why does that matter for depth?
4. How could you detect dead ReLU units during training?

<details markdown="1">
<summary>Answers</summary>

1. Pre-activations 2x − 1 are −3, −1, 1 and 3. Only the last two are positive, so **2 of 4 (50%)** activate.
2. z = 4 − 5 = −1, so h = 0 and ReLU′ = 0. dL/dw₁ = **0**: the unit is inactive for this example and cannot learn from it.
3. σ′(z) = σ(z)(1 − σ(z)), which peaks at z = 0 where σ = 0.5, giving 0.25. Multiplying many values ≤ 0.25 shrinks gradients exponentially with depth.
4. Log the fraction of units in each layer that output zero for every example in a batch (or an epoch). Units at 100% zeros across many batches are dead. Rising counts after a learning-rate change are a warning sign.

</details>

*Last reviewed: 2026-12-16*

**Next** → [5.3 Training and regularization](training-and-regularization.md)
