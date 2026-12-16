[Back to chapter](README.md) | [Back to book](../../README.md)

# 1.3 Gradients and learning rates

A derivative gives the local slope of a loss. Gradient descent subtracts a fraction of that slope from the current parameter.

Training a model means searching for the weights that make its mistakes small. With millions of weights you cannot try every combination. Instead, you measure which direction makes the loss go down and take a small step that way, again and again. This lesson works through that loop with one parameter, so that every number can be checked by hand.

## Learning objectives

After this lesson you can:

- define a loss function and explain what it measures;
- compute a derivative and read its sign and size;
- apply the gradient-descent update rule by hand;
- diagnose learning rates that are too small, well chosen, oscillating or divergent.

## Loss functions

A **loss** is a single number that says how bad the current parameters are on the training data. Lower is better. For a numeric prediction, the most common choice is **squared error**:

```
loss(w) = (prediction(w) − target)²
```

Squaring makes every error positive and penalizes large errors more than small ones. In this lesson we use the simplest possible model, a single parameter w whose ideal value is 3:

```
L(w) = (w − 3)²
```

You can think of w as the weight a router puts on the word “refund”, and of 3 as the value that best fits historical tickets. The model does not know that 3 is correct. It can only evaluate L and its slope at the current w.

## Derivatives and gradients

The **derivative** dL/dw tells you how fast the loss changes as w moves. For L(w) = (w − 3)², the chain rule gives

```
dL/dw = 2(w − 3)
```

- The **sign** says which way is uphill. At w = 1 the derivative is −4: increasing w decreases the loss.
- The **size** says how steep the slope is. Far from the minimum the slope is large, and near the minimum it approaches zero.

With many parameters, the derivatives with respect to each one form a vector called the **gradient**, written ∇L. Everything below works the same way, one coordinate at a time.

## The update rule

Gradient descent moves *against* the gradient:

```
w_new = w − η × dL/dw
```

The **learning rate** η (eta) sets the step size as a fraction of the slope. It is the most important hyperparameter in most training runs.

## Worked example

For loss (w − 3)² at w = 1, the slope is −4. A learning rate of 0.25 moves w to 2 and cuts loss from 4 to 1. A rate of 1 jumps to 5 and leaves loss unchanged.

Let us trace several steps for different learning rates, always starting from w = 1 (loss 4).

| Step | η = 0.1 | η = 0.25 | η = 0.5 | η = 1.0 | η = 1.1 |
|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1 | 1.400 | 2.000 | 3.000 | 5.000 | 5.400 |
| 2 | 1.720 | 2.500 | 3.000 | 1.000 | 0.120 |
| 3 | 1.976 | 2.750 | 3.000 | 5.000 | 6.456 |

Each column tells a different story:

- **η = 0.1, too small.** Progress is steady but slow. Each step closes only 20% of the remaining gap.
- **η = 0.25, reasonable.** Each step halves the gap: 2 → 1 → 0.5. The loss falls 4 → 1 → 0.25 → 0.0625.
- **η = 0.5, perfect for this loss.** The update 1 − 0.5 × (−4) = 3 lands exactly on the minimum. This only happens because the loss is a perfect parabola. Real losses are not.
- **η = 1.0, oscillating.** The step overshoots to 5, where the loss is again 4, then bounces back to 1. It never improves.
- **η = 1.1, diverging.** Each bounce lands farther away. The loss grows without bound, and in a real network you would see it become `inf` or `NaN`.

### Why the threshold is where it is

For this loss, one update gives

```
w_new − 3 = (1 − 2η)(w − 3)
```

The distance to the minimum is multiplied by (1 − 2η) on every step. It shrinks when |1 − 2η| < 1, that is when 0 < η < 1. At η = 1 the factor is −1 and the parameter flips sides forever. Above 1 the factor's size exceeds 1 and errors grow. Steeper losses (larger curvature) have smaller safe learning rates, which is why a rate that works for one model can blow up another.

## In Python

```python
def loss(w):
    return (w - 3) ** 2


def grad(w):
    return 2 * (w - 3)


def descend(w, lr, steps):
    history = [w]
    for _ in range(steps):
        w = w - lr * grad(w)
        history.append(round(w, 4))
    return history


for lr in (0.1, 0.25, 0.5, 1.0, 1.1):
    path = descend(1.0, lr, steps=3)
    print(lr, path, round(loss(path[-1]), 4))
```

In frameworks such as PyTorch you never write `grad` by hand. Automatic differentiation computes it (Chapter 5), and an optimizer object applies the update. The loop is still the one above.

## Beyond plain gradient descent

Real training adds a few refinements, each of which you will meet later:

- **Stochastic gradient descent (SGD)** estimates the gradient from a mini-batch of examples instead of the full dataset. The estimate is noisy but cheap.
- **Momentum** averages recent gradients so that steps keep moving in consistent directions and damp out oscillation.
- **Adaptive optimizers** such as Adam scale the step size separately for each parameter.
- **Learning-rate schedules** start with a short warm-up, then decay the rate over training so that early steps explore and late steps settle.

None of these change the core idea: measure the slope, step downhill, and choose the step size carefully.

## Common pitfalls

- **Adding the gradient instead of subtracting it.** The loss climbs steadily. Check the sign of your update.
- **Learning rate too high.** The loss oscillates or becomes `NaN`. Reduce η by a factor of 3 to 10 and retry.
- **Learning rate too low.** The loss barely moves, and you may conclude that the model cannot learn. Try a quick range sweep over several orders of magnitude, for example 1e−4 to 1e−1.
- **Reading one step.** A single noisy mini-batch can raise the loss. Judge progress over many steps.
- **Unscaled features.** If one input ranges up to 10,000 and another up to 1, the loss surface is a steep, narrow valley, and no single learning rate suits both directions. Scaling (Chapter 2) fixes this.

## Key takeaways

- A loss turns “how wrong are we?” into a single number to minimize.
- The derivative's sign gives the downhill direction and its size gives the steepness.
- Gradient descent repeats w ← w − η × gradient.
- The learning rate trades speed against stability. Too large oscillates or diverges and too small wastes compute.

## Check your understanding

1. Compute the next two steps at rate 1. Why does the loss stop improving?
2. Starting at w = 5 with η = 0.25, what are the next two values of w?
3. If the loss were L(w) = 4(w − 3)², what is the largest learning rate that still converges?
4. Your training loss is flat for 1,000 steps. Name two different explanations and how you would tell them apart.

<details markdown="1">
<summary>Answers</summary>

1. From w = 5 the slope is 4, so w = 5 − 4 = 1. From w = 1 the slope is −4, so w = 5 again. The loss is 4 at both points. With factor 1 − 2η = −1, each step overshoots by exactly the distance it should have travelled.
2. The slope at 5 is 4, so w = 5 − 1 = 4. The slope at 4 is 2, so w = 4 − 0.5 = 3.5. Each step halves the gap, just as from the other side.
3. The derivative is 8(w − 3), so the factor is 1 − 8η. Convergence needs |1 − 8η| < 1, so η < 0.25. Steeper losses need smaller rates.
4. The learning rate may be too small: try a larger rate and see whether the loss moves. Alternatively, the gradients may be zero or blocked, for example by dead ReLU units, a detached tensor or a bug that never calls the optimizer step. Print the gradient norms. If they are zero, the problem is not the step size.

</details>

*Last reviewed: 2026-12-16*

**Next** → [Chapter 1 lab](homework/questions.md)
