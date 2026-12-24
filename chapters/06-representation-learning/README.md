# Chapter 6 — Representation Learning

Find related tickets even when customers use different words.

## Why this chapter matters

“Refund”, “money back” and “charge reversed” describe the same request, yet they share no words. Keyword features from Part II cannot see that. Learned representations, called embeddings, map text into a space where meaning is measured by distance. That single idea powers duplicate detection, theme discovery, anomaly alerts and the vector retrieval behind the assistant in Part IV. This chapter teaches how to use embeddings, how to group and monitor with them, and how they are trained.

## What you will be able to do

- Choose a similarity function, run nearest-neighbour search and evaluate it with recall@k.
- Cluster tickets with k-means, choose k, and flag anomalies with robust statistics.
- Explain contrastive training, compute an InfoNCE loss and design hard-negative evaluation slices.

## Prerequisites

[Lesson 1.1](../01-mathematics-for-ai/vectors-and-dot-products.md) on dot products and cosine similarity, and [Chapter 5](../05-deep-learning/README.md) on neural networks and training loops.

## Table of contents

### [6.1 Embeddings and similarity](embeddings-and-similarity.md)

An embedding maps an item into a numeric vector. Training determines which similarities the geometry preserves. Compare retrieval against labeled examples. Covers dense and sparse vectors, dot product, cosine and Euclidean distance, nearest-neighbour search and domain evaluation.

### [6.2 Clustering and anomaly detection](clustering-and-anomaly-detection.md)

K-means assigns each point to its nearest centroid and recomputes each centroid as the mean of its assigned points. Covers convergence, outlier sensitivity, choosing k, robust anomaly scores and turning clusters into action.

### [6.3 Contrastive learning](contrastive-learning.md)

A contrastive objective encourages matched items to score above mismatches. The choice of negative examples shapes what a model learns to distinguish. Covers InfoNCE, in-batch and hard negatives, temperature, false negatives and targeted evaluation slices.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Embedding | Dense learned vector representing an item's meaning |
| Cosine similarity | Similarity of direction, ignoring length |
| Nearest-neighbour search | Finding the stored vectors most similar to a query |
| Recall@k | Share of a query's relevant items found in the top k, averaged over queries |
| K-means | Clustering by alternating assignment and centroid updates |
| Inertia | Sum of squared distances from points to their centroids |
| Robust z-score | (x − median) / MAD, an outlier score that outliers cannot distort |
| Contrastive loss | Loss that ranks a positive above negatives |
| Hard negative | A wrong item that the model currently finds similar |
| False negative | An item used as a negative that is actually correct |

## Practical workflow

1. Pick two or three candidate embedding models.
2. Label 100–200 queries (or pairs) from your own tickets.
3. Measure recall@k for each model with its intended similarity function.
4. If none is good enough on the distinctions you need, fine-tune with contrastive pairs and filtered hard negatives.
5. Re-embed the index whenever the model changes, and version both together.

## Homework

[Practice nearest](homework/questions.md)

[Back to book](../../README.md)
