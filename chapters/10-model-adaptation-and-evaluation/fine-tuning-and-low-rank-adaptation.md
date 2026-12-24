[Back to chapter](README.md) | [Back to book](../../README.md)

# 10.2 Fine-tuning and low-rank adaptation

Supervised fine-tuning teaches behavior from curated input and output pairs. Low-rank adaptation models a weight update as a product of two smaller trainable matrices.

Prompting and retrieval change what the model *sees*. Fine-tuning changes the model *itself*. It is the right tool for some problems, such as consistent format, house style, domain-specific classification and reasoning patterns the base model gets wrong, and the wrong tool for others, especially facts that change. This lesson explains when to fine-tune, how to prepare data, and why parameter-efficient methods such as LoRA have made adaptation practical on modest hardware.

## Learning objectives

After this lesson you can:

- decide between prompting, retrieval and fine-tuning for a given failure category;
- prepare a supervised fine-tuning dataset and split it to test generalization;
- compute the parameter savings of a LoRA adapter;
- recognize overfitting, forgetting and evaluation leakage in fine-tuning.

## When to fine-tune

| Problem | Better first tool | Why |
|---|---|---|
| Needs current policy facts | Retrieval (Chapter 8) | Facts change. Retraining for every policy update is slow and error-prone |
| Ignores a clear instruction | Prompt changes, examples (9.1) | Cheap to try, and easy to measure and revert |
| Inconsistent output format | Constrained decoding plus validation | Solves format without training |
| Style or tone hard to describe in words | **Fine-tuning** | Many examples teach what instructions cannot |
| Domain classification with many labels | **Fine-tuning** (often of a small model) | Learned decision boundaries beat long prompts |
| Long prompt with many examples is too slow or costly | **Fine-tuning** | Bakes the examples into weights and shortens the prompt |
| Large model is accurate but too costly for one narrow task | **Distillation** into a small model (11.4) | The small model learns from the large one's outputs |
| Model misreads evidence in a consistent way | Prompting first, then **fine-tuning** | Only if error analysis (10.1) shows it is a reasoning failure |

A useful rule: **fine-tune for behavior, retrieve for knowledge.**

## Supervised fine-tuning (SFT)

SFT continues training on pairs of (input, desired output) using the same next-token loss as pretraining (lesson 7.3), usually computed only on the output tokens. For the support assistant, an example might be:

```
input:  <ticket text> + <retrieved passages> + <instructions>
output: <an agent-approved draft reply with correct citations>
```

### Preparing data

- **Source from real, approved work.** Drafts that agents sent with few or no edits, or edited drafts in their final form.
- **Match the production format exactly.** Same prompt template, same passage formatting, same output schema. A mismatch teaches the wrong pattern.
- **Cover the categories**, including abstentions. If every example answers, the tuned model will stop abstaining.
- **Clean ruthlessly.** A few hundred excellent examples often beat thousands of noisy ones. Remove personal data that is not needed (Chapter 12).
- **Split by customer and time** (Chapter 2). Examples from the same customer or incident on both sides make evaluation meaningless.

## Low-rank adaptation (LoRA)

Full fine-tuning updates every weight. For a large model, that needs memory for the weights, their gradients and optimizer state, several times the model size, plus a full copy of the model per fine-tuned variant.

**LoRA** freezes the original weights W and learns a low-rank update:

```
W' = W + ΔW,    ΔW = B A
W: (d_out × d_in)   B: (d_out × r)   A: (r × d_in),   r ≪ d_in, d_out
```

Only A and B are trained. Typically B is initialized to zero, so training starts exactly from the base model's behavior, and the update is scaled by a constant α / r. The bet is that the *change* needed for a specific task lives in a small subspace, even though the full weights do not.

## Worked example

For a 1,024 by 1,024 weight matrix, a rank-eight update uses 1,024 × 8 + 8 × 1,024 = 16,384 trainable values. The original 1,048,576 weights remain present and frozen.

Step by step:

1. **Full update.** ΔW has 1,024 × 1,024 = **1,048,576** values.
2. **LoRA, rank 8.** B has 1,024 × 8 = 8,192 values and A has 8 × 1,024 = 8,192, for **16,384** in total.
3. **Ratio.** 16,384 / 1,048,576 = **1.56%** of the full update, 64 times fewer trainable values.
4. **Across a model.** If adapters are applied to, say, the four attention projections in each of 24 layers, that is 96 such matrices, 96 × 16,384 ≈ 1.57 million trainable values. Saved as 16-bit numbers, that is about 3 MB per adapter, while the base model stays shared.
5. **Serving.** You can merge B A into W for zero added latency, or keep adapters separate and switch between them per request (one base model, many tenant- or task-specific adapters).

| Rank r | Trainable values for a 1,024 × 1,024 matrix | Share of full |
|---|---|---|
| 1 | 2,048 | 0.20% |
| 8 | 16,384 | 1.56% |
| 64 | 131,072 | 12.5% |
| 512 | 1,048,576 | 100% (no savings) |

Higher rank means more capacity and more risk of overfitting a small dataset. Ranks of 4–32 are common starting points. **QLoRA** goes further by storing the frozen base weights in 4-bit precision during training, which cuts memory again (lesson 11.4 explains quantization).

## Overfitting and forgetting

- **Overfitting.** Training loss falls while validation quality stalls or drops. Use the early-stopping discipline from [lesson 5.3](../05-deep-learning/training-and-regularization.md): evaluate after each epoch on held-out examples and keep the best checkpoint. A small number of epochs (1–3) is typical for SFT.
- **Forgetting.** The tuned model gets better at drafting replies and worse at things it used to do, such as following unusual instructions, abstaining, or handling other languages. Evaluate on a broad regression set, not only the fine-tuning task.
- **Memorization.** The model reproduces training replies verbatim, including names or order numbers. Remove unnecessary personal data before training and test for regurgitation.

## In Python

```python
def lora_params(d_in, d_out, rank):
    return d_out * rank + rank * d_in


def full_params(d_in, d_out):
    return d_in * d_out


for r in (1, 8, 64):
    lora, full = lora_params(1024, 1024, r), full_params(1024, 1024)
    print(r, lora, f"{lora / full:.2%}")


# A rank-1 update in miniature: B (3x1) times A (1x2) gives a 3x2 matrix.
B = [[1], [0], [2]]
A = [[0.5, -1]]
delta = [[b[0] * a for a in A[0]] for b in B]
print(delta)  # [[0.5, -1], [0.0, 0], [1.0, -2]]: every row is a multiple of A
```

The last example shows what “low rank” means: every row of ΔW is a multiple of the same row vector A, so the update can only push the weights along a few directions.

## Common pitfalls

- **Fine-tuning for facts.** The model learns this month's policy and is wrong next month, with no citation to reveal the problem.
- **Training and evaluation overlap** across customers, incidents or near-duplicate tickets.
- **Training data that never abstains**, which produces a model that answers everything.
- **Format drift** between training examples and the production prompt.
- **Evaluating only on the target task**, missing regressions elsewhere.

## Key takeaways

- Fine-tune for behavior (style, format, classification, consistent reasoning patterns), and retrieve for knowledge.
- SFT data should come from approved real work, match the production format exactly, and be split by customer and time.
- LoRA trains a low-rank update B A to frozen weights: d_out × r + r × d_in parameters instead of d_out × d_in.
- Guard against overfitting, forgetting and memorization with held-out and broad regression evaluations.

## Check your understanding

1. Which examples should stay out of training to test generalization to new customers?
2. How many trainable values does a rank-16 adapter add to a 4,096 × 1,024 matrix? What share of the full matrix is that?
3. Error analysis shows 60% of failures are retrieval misses. A colleague proposes fine-tuning. What do you say?
4. After fine-tuning, the abstention rate on unanswerable questions falls from 90% to 30%. What probably happened, and how would you fix it?

<details markdown="1">
<summary>Answers</summary>

1. All tickets from a held-out set of customers, chosen before training and preferably from a later period. Keep every example from those customers (and their related incidents) out of training, so the evaluation measures performance on unseen customers.
2. 4,096 × 16 + 16 × 1,024 = 65,536 + 16,384 = **81,920**, which is 81,920 / 4,194,304 ≈ **1.95%**.
3. Fine-tuning cannot put missing evidence into the prompt, so at best it addresses the other 40%. Fix retrieval first, then re-run error analysis.
4. The training set had few or no abstention examples, so the model learned to always answer. Add approved abstention examples (with their hand-off format), retrain, and include unanswerable questions in the evaluation gate.

</details>

*Last reviewed: 2026-12-16*

**Next** → [10.3 Human and automated evaluation](human-and-automated-evaluation.md)
