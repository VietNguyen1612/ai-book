[Back to chapter](README.md) | [Back to book](../../README.md)

# 6.3 Contrastive learning

A contrastive objective encourages matched items to score above mismatches. The choice of negative examples shapes what a model learns to distinguish.

[Lesson 6.1](embeddings-and-similarity.md) said that an embedding's geometry is a learned opinion about similarity. **Contrastive learning** is how that opinion is usually trained. You show the model pairs that should be close and items that should be far, and penalize it when the wrong items score higher. It needs no class labels, only pairs, which a support desk already has in abundance: questions and the articles that resolved them, duplicates merged by agents, and tickets and the macros used to answer them.

## Learning objectives

After this lesson you can:

- describe anchors, positives and negatives, and where to get them from support data;
- compute the InfoNCE (softmax contrastive) loss for a small example;
- explain the role of in-batch negatives, hard negatives and temperature;
- recognize false negatives and build an evaluation set that tests the distinctions you care about.

## Anchors, positives and negatives

Each training example has:

- an **anchor**, such as a customer question;
- a **positive**, an item that should be close to the anchor, such as the policy passage that answered it;
- one or more **negatives**, items that should be farther away than the positive.

Sources of positive pairs in a support desk:

| Anchor | Positive | Notes |
|---|---|---|
| Ticket text | Knowledge-base article linked when it was resolved | Strong signal if agents link carefully |
| Ticket | Ticket an agent merged as a duplicate | Good for de-duplication |
| Customer question | Agent's final answer | Teaches question → answer matching |
| Article title | Article body | Cheap, but only teaches topical matching |

## The InfoNCE loss

The most common contrastive objective treats retrieval as classification: *which of these candidates is the positive?* With similarity scores s (usually cosine) and a **temperature** τ:

```
loss = −log( exp(s₊/τ) / (exp(s₊/τ) + Σ exp(s₋/τ)) )
```

This is the softmax cross-entropy loss, with the positive as the correct class. Minimizing it raises s₊ and lowers every s₋, but it focuses on the negatives that currently score closest to the positive, because those dominate the denominator.

### In-batch negatives

Scoring negatives is expensive if you fetch them separately. A standard trick: in a batch of B (anchor, positive) pairs, each anchor uses the *other* B − 1 positives as its negatives. A batch of 256 gives 255 negatives per anchor for free. Larger batches usually train better embeddings.

### Temperature

τ controls how sharply the loss focuses on the hardest negatives. A small τ (e.g. 0.05) magnifies small score differences, so the model works hard on near-misses. A large τ treats all negatives more evenly. It is a hyperparameter, sometimes learned.

## Worked example

Pair a refund question with the correct policy. A shipping document is an easy negative. A refund policy for a different region is harder. Check that both policies cannot legitimately answer the same query before training.

Take the anchor “Can I get a refund on an unopened item? I'm in Canada.” and three candidates, with scores already divided by τ:

| Candidate | Role | s/τ | exp(s/τ) |
|---|---|---|---|
| Canada refund policy | positive | 2.0 | 7.39 |
| Shipping times | easy negative | 0.0 | 1.00 |
| Australia refund policy | hard negative | 1.0 | 2.72 |

Loss = −ln(7.39 / (7.39 + 1.00 + 2.72)) = −ln(0.665) ≈ **0.41**.

- The **easy negative** contributes little to the denominator. The model already separates shipping from refunds, so it learns almost nothing from it.
- The **hard negative** contributes more. If its score rises to 2.0 (tied with the positive), the loss becomes −ln(7.39 / 15.78) ≈ **0.76**. The gradient pushes the model to encode region, which is exactly the distinction the support assistant needs.

### The false-negative trap

Before using the Australian policy as a negative, check that it cannot also answer the question. If both regions share an identical clause, for example “unopened items may be returned within 30 days”, then for a question that does not depend on region, the “negative” is actually correct. Training against it teaches the model to push apart passages that should be close. Mining hard negatives by taking the top-ranked non-positive results from the current model is effective, but it surfaces many such false negatives. Filter them with metadata (same clause ID, same answer) or a quick human review.

## Evaluating what was learned

A test set built from random pairs mostly measures topical similarity, which any decent model already handles. Build targeted slices instead:

- **Topical slice.** Refund questions against refund versus shipping documents.
- **Regional slice.** Refund questions for region X against refund policies for several regions, where only one is correct.
- **Version slice.** Questions whose answer changed between policy revisions.

Report recall@1 on each slice separately. A model can improve overall while getting *worse* on the regional slice. Aggregates hide that.

## In Python

```python
import math


def info_nce(pos, negs, tau=1.0):
    logits = [pos / tau] + [n / tau for n in negs]
    m = max(logits)  # subtract the max for numerical stability
    denom = sum(math.exp(z - m) for z in logits)
    return -(logits[0] - m - math.log(denom))


print(round(info_nce(2.0, [0.0, 1.0]), 2))  # 0.41
print(round(info_nce(2.0, [0.0, 2.0]), 2))  # 0.76

# Temperature sharpens the focus on the hardest negative.
for tau in (1.0, 0.5, 0.1):
    print(tau, round(info_nce(0.8, [0.1, 0.7], tau), 3))


# In-batch negatives: a B x B similarity matrix, positives on the diagonal.
sim = [[0.9, 0.2, 0.4],
       [0.1, 0.8, 0.3],
       [0.5, 0.2, 0.7]]
batch_loss = sum(
    info_nce(sim[i][i], [sim[i][j] for j in range(3) if j != i], tau=0.1)
    for i in range(3)
) / 3
print(round(batch_loss, 3))
```

## Common pitfalls

- **Only easy negatives.** Loss falls quickly but the model never learns fine distinctions.
- **Unfiltered hard negatives.** False negatives teach contradictions.
- **Duplicate positives within a batch.** If two anchors share the same positive article, in-batch negatives include a copy of the correct answer. De-duplicate batches.
- **Evaluating on the training distribution only.** Build slices for the distinctions that matter.
- **Forgetting to re-embed.** After fine-tuning, the index must be rebuilt with the new model (lesson 6.1).

## Key takeaways

- Contrastive learning trains embeddings from (anchor, positive, negatives), and support data provides many natural pairs.
- InfoNCE is softmax cross-entropy over one positive and many negatives, and in-batch negatives make it cheap.
- Hard negatives teach fine distinctions, provided they are true negatives.
- Evaluate with targeted slices that separate topical similarity from the correctness you need.

## Check your understanding

1. How would you build a test set that separates semantic similarity from regional correctness?
2. In the worked example, what is the loss if the hard negative's score falls to 0.0?
3. Why do larger batches tend to help when using in-batch negatives?
4. Agents often link the *same* generic article to many tickets. What problem does that cause for contrastive training?

<details markdown="1">
<summary>Answers</summary>

1. Collect questions that name a region, and for each, include as candidates the correct regional policy plus the same policy for other regions (topically identical, wrong answer). Measure recall@1 on that slice separately from a slice where the negatives differ in topic.
2. −ln(7.39 / (7.39 + 1 + 1)) = −ln(0.787) ≈ **0.24**.
3. Each anchor sees more negatives, which raises the chance that some are hard, and gives a better approximation of the full retrieval problem the model will face.
4. That article becomes the positive for very diverse questions, so the model learns to place it near everything. Duplicates in a batch also create false negatives. Down-weight or cap generic articles, and de-duplicate positives within batches.

</details>

*Last reviewed: 2026-12-16*

**Next** → [Chapter 6 lab](homework/questions.md)
