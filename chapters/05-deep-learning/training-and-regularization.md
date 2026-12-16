[Back to chapter](README.md) | [Back to book](../../README.md)

# 5.3 Training and regularization

Run a forward pass, compute loss, clear old gradients, backpropagate and step the optimizer. Compare validation loss after each epoch in evaluation mode.

You now have every ingredient: tensors and layers (5.1), activations and gradients (5.2), and the update rule (1.3). This lesson assembles them into a training loop, shows how to read its curves, and introduces the regularization tools that keep a flexible network from memorizing the training tickets.

## Learning objectives

After this lesson you can:

- write the five steps of a training step in the correct order;
- explain epochs, mini-batches and the difference between training and evaluation mode;
- read training and validation curves and choose a checkpoint;
- apply early stopping, weight decay, dropout and data augmentation, and know what each targets.

## The training loop

One **epoch** is one pass through the training data, split into **mini-batches**. For each batch:

1. **Forward pass.** Compute predictions from the current weights.
2. **Loss.** Compare predictions with labels, for example cross-entropy for queue classification.
3. **Zero gradients.** Clear the gradients left over from the previous step. Frameworks accumulate them by default.
4. **Backward pass.** Compute the gradient of the loss with respect to every parameter.
5. **Optimizer step.** Update the parameters, for example w ← w − η∇L.

After each epoch, switch to **evaluation mode**, compute the validation loss (and the metrics you care about) without updating weights, then switch back.

In PyTorch, the core of it looks like this (shown for reading; it needs `torch` installed):

```
for epoch in range(num_epochs):
    model.train()
    for X, y in train_loader:
        logits = model(X)              # 1. forward
        loss = loss_fn(logits, y)      # 2. loss
        optimizer.zero_grad()          # 3. clear old gradients
        loss.backward()                # 4. backpropagate
        optimizer.step()               # 5. update
    model.eval()
    with torch.no_grad():
        val_loss = evaluate(model, val_loader)
```

### Why evaluation mode matters

Some layers behave differently during training. **Dropout** randomly zeroes activations in training and does nothing in evaluation. **Batch normalization** uses batch statistics in training and stored running averages in evaluation. Forgetting `model.eval()` makes validation scores noisy and pessimistic. Forgetting `model.train()` afterwards silently disables dropout for the rest of training.

## Reading the curves

Plot training loss and validation loss per epoch. Typical patterns:

| Pattern | Likely meaning | Response |
|---|---|---|
| Both high and flat | Underfitting or a bug | Check the learning rate and the data pipeline, and try overfitting one batch |
| Both falling together | Still learning | Keep training |
| Training falls, validation rises | Overfitting | Stop early and regularize |
| Validation far below training | Dropout active only in training, or easier validation data | Check data splits and evaluation mode |
| Loss spikes to `NaN` | Exploding gradients or a learning rate that is too high | Lower the learning rate and clip gradients |

## Worked example

Training loss drops from 0.6 to 0.2 while validation loss reaches 0.4 and then rises to 0.7. Save the checkpoint at the validation minimum. Investigate duplicates and distribution shifts before attributing every gap to overfitting.

Suppose the log reads:

| Epoch | Train loss | Val loss |
|---|---|---|
| 1 | 0.60 | 0.62 |
| 2 | 0.45 | 0.50 |
| 3 | 0.35 | 0.42 |
| 4 | 0.30 | **0.40** |
| 5 | 0.25 | 0.48 |
| 6 | 0.22 | 0.59 |
| 7 | 0.20 | 0.70 |

1. **Choose the checkpoint.** Epoch 4 has the lowest validation loss. Save weights whenever validation improves, and restore the best one at the end.
2. **Early stopping.** With a *patience* of 2 epochs (stop after two epochs without improvement), training would end after epoch 6, wasting little compute.
3. **Check before blaming overfitting.** A widening gap can also come from:
   - **duplicates.** Training contains near-copies of tickets, so the model memorizes them and training loss falls fast while new tickets look harder.
   - **distribution shift.** The validation period (say, after a product launch) contains ticket types rare in training. Its loss was always going to be higher.
   - **label noise.** Inconsistent labels in training that the model eventually memorizes.

   Each has a different fix (deduplicate, rebalance or refresh the data, relabel), and none of them is “add more dropout”.

## Regularization toolbox

| Technique | What it does | Main knob |
|---|---|---|
| Early stopping | Stops before the network memorizes | Patience, monitored metric |
| Weight decay (L2) | Pulls weights toward zero on every step | Decay coefficient, e.g. 0.01 |
| Dropout | Randomly zeroes a fraction of activations in training | Drop probability, e.g. 0.1–0.5 |
| Data augmentation | Creates label-preserving variations of inputs | Which transforms are safe |
| Smaller model | Fewer parameters to memorize with | Width and depth |
| More data | Usually the most effective regularizer | Labeling budget |

For text, augmentation must preserve meaning. Swapping product names or rephrasing templates can work, but randomly deleting words may delete the word “not”.

## A sanity check: overfit one batch

Before a long run, take a single batch of, say, 8 tickets and train on it repeatedly. A correctly wired network should drive the loss on that batch to near zero within a few hundred steps. If it cannot, the problem is not regularization or data size. It is a bug: labels misaligned with inputs, a missing `zero_grad`, a frozen layer, or a loss that receives probabilities instead of logits.

## In Python

The loop below trains a one-feature logistic model with mini-batch gradient descent and early stopping, using only the standard library. The feature is a standardized “urgency word count”.

```python
import math
import random

rng = random.Random(0)


def make(n):
    rows = []
    for _ in range(n):
        y = 1 if rng.random() < 0.3 else 0
        x = rng.gauss(1.0 if y else -0.5, 1.0)
        rows.append((x, y))
    return rows


train, val = make(200), make(100)


def loss(w, b, rows):
    total = 0.0
    for x, y in rows:
        p = 1 / (1 + math.exp(-(w * x + b)))
        p = min(max(p, 1e-9), 1 - 1e-9)
        total -= y * math.log(p) + (1 - y) * math.log(1 - p)
    return total / len(rows)


w = b = 0.0
best = (float("inf"), w, b, 0)
patience, bad_epochs = 3, 0
for epoch in range(1, 51):
    rng.shuffle(train)
    for i in range(0, len(train), 20):            # mini-batches of 20
        batch = train[i:i + 20]
        gw = gb = 0.0
        for x, y in batch:                         # forward + backward
            p = 1 / (1 + math.exp(-(w * x + b)))
            gw += (p - y) * x / len(batch)
            gb += (p - y) / len(batch)
        w, b = w - 0.5 * gw, b - 0.5 * gb          # optimizer step
    v = loss(w, b, val)                            # evaluation
    if v < best[0]:
        best, bad_epochs = (v, w, b, epoch), 0
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            break

print(f"stopped after epoch {epoch}; best val loss {best[0]:.3f} at epoch {best[3]}")
```

A model this small barely overfits, so early stopping mostly saves compute here. With a large network on a few thousand tickets, the same logic decides between a useful model and a memorizer.

## Common pitfalls

- **Missing `zero_grad`.** Gradients accumulate across steps and the effective learning rate keeps growing.
- **Evaluating in training mode** with dropout active.
- **Selecting the checkpoint on the test set.** Use validation data and keep test untouched.
- **Shuffling validation data together with training data.** This leaks information and violates the split from Chapter 2.
- **Reading one run.** Random initialization and batch order change results. Compare important configurations over a few seeds.

## Key takeaways

- A training step is forward, loss, zero gradients, backward, step, in that order.
- Evaluate in evaluation mode after each epoch and keep the checkpoint with the best validation score.
- A widening train–validation gap can come from overfitting, duplicates, shift or label noise. Diagnose before you regularize.
- Overfitting a single batch is a fast test of whether the pipeline can learn at all.

## Check your understanding

1. How would you verify that the network can learn a single tiny batch?
2. In the epoch table, with patience 1, at which epoch would training stop, and which checkpoint would you keep?
3. Validation loss is consistently *lower* than training loss. Give two possible explanations.
4. Why can random word deletion be a harmful augmentation for urgency classification?

<details markdown="1">
<summary>Answers</summary>

1. Take 4–16 examples, disable regularization (dropout and weight decay), train on only that batch for a few hundred steps, and confirm that the loss approaches zero and that the predictions match the labels. If not, debug the pipeline before scaling up.
2. Epoch 5 is the first without improvement, so training stops after epoch 5. Keep the epoch 4 checkpoint.
3. Dropout (or other noise) is active during training-loss computation but not during validation. Alternatively, the validation set is easier, for example a quieter period or fewer ambiguous tickets. A leak from training into validation is also possible.
4. It can delete the words that carry the label, such as “not”, “urgent” or “down”, creating examples whose true label differs from the one they inherit. The model then learns from wrong labels.

</details>

*Last reviewed: 2026-12-16*

**Next** → [Chapter 5 lab](homework/questions.md)
