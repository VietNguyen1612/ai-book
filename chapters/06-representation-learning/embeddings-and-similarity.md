[Back to chapter](README.md) | [Back to book](../../README.md)

# 6.1 Embeddings and similarity

An embedding maps an item into a numeric vector. Training determines which similarities the geometry preserves. Compare retrieval against labeled examples.

Word counts treat “refund” and “money back” as unrelated, because they share no words. **Embeddings** fix that by placing items with similar meaning near each other in a learned vector space. They power duplicate-ticket detection, “similar resolved tickets” panels, clustering, and the vector retrieval in [Chapter 8](../08-retrieval-augmented-generation/README.md). This lesson explains what embeddings capture, how to compare them, and how to check that “near” means what you need it to mean.

## Learning objectives

After this lesson you can:

- explain what an embedding is and where its geometry comes from;
- compare dot product, cosine similarity and Euclidean distance, and know when they agree;
- run nearest-neighbour search and evaluate it with labeled pairs;
- recognize the limits of off-the-shelf embeddings for domain-specific distinctions.

## From sparse counts to dense vectors

A bag-of-words vector (lesson 1.1) has one dimension per vocabulary word. It is **sparse**, with mostly zeros, and two tickets are similar only if they share exact words. An **embedding** is **dense**: a few hundred to a few thousand dimensions, all nonzero, produced by a neural network.

| | Bag of words | Embedding |
|---|---|---|
| Dimensions | Vocabulary size (10⁴–10⁶) | Fixed, e.g. 384–3,072 |
| Values | Counts, mostly zero | Real numbers, all nonzero |
| “refund” vs “money back” | Unrelated | Close |
| Meaning of one dimension | One word | Usually none on its own |

## Where the geometry comes from

An embedding model is trained so that items that should be similar end up close. *Which* items count as similar depends on the training objective:

- Models trained on paraphrase pairs place paraphrases together.
- Models trained on question–answer pairs place a question near its answer, even when the wording differs.
- Models trained on general web text may place “refund policy for Canada” and “refund policy for Australia” almost on top of each other, because they are topically identical, even though for a support assistant they are different answers.

The geometry is a learned opinion about similarity. Lesson 6.3 shows how that opinion is trained, and this lesson shows how to test it.

## Measuring similarity

For embeddings q (query) and d (document):

```
dot(q, d)       = Σ qᵢ dᵢ
cosine(q, d)    = dot(q, d) / (‖q‖ ‖d‖)
euclidean(q, d) = √Σ (qᵢ − dᵢ)²
```

If every vector is **normalized** to length 1, the three agree on ranking: cosine equals the dot product, and squared Euclidean distance equals 2 − 2 × cosine. Many embedding APIs return normalized vectors for this reason. If vectors are *not* normalized, the dot product rewards magnitude, and the choice matters.

## Worked example

For query (1, 0), candidates (3, 4) and (1, 0) score 3 and 1 by dot product. Cosine similarity gives 0.6 and 1. Direction and magnitude produce different rankings.

Step by step:

| Candidate | Dot with (1, 0) | Length | Cosine | Euclidean distance |
|---|---|---|---|---|
| A = (3, 4) | 3 | 5 | 3/5 = 0.6 | √(4 + 16) ≈ 4.47 |
| B = (1, 0) | 1 | 1 | 1/1 = 1.0 | 0 |

- **Dot product** ranks A first: it is long, and even its partial alignment produces a large score.
- **Cosine** ranks B first: it points in exactly the query's direction.
- **Euclidean distance** also ranks B first.

If A is long because it is a long policy document that mentions everything, the dot product favours it for the wrong reason. If the model was trained with dot products so that length encodes relevance or popularity, then the dot product is the intended score. **Use the similarity function the model was trained with.** The model card or API documentation usually says.

## Nearest-neighbour search

To find tickets similar to a new one:

1. Embed every resolved ticket once and store the vectors in an index.
2. Embed the new ticket.
3. Return the k stored vectors with the highest similarity.

For a few hundred thousand vectors, an exact scan (one matrix multiplication) is fast. Beyond that, **approximate nearest-neighbour** (ANN) indexes such as HNSW or IVF trade a little recall for large speedups. Chapter 8 covers indexing in detail.

## Evaluating embeddings

Never assume an embedding model fits your domain. Build a small labeled set:

- **Pairs** labeled duplicate / not duplicate (for de-duplication), or
- **Queries** with their known relevant documents (for retrieval).

Then measure what you will use. For retrieval, that is **recall@k**: the fraction of a query's relevant items that appear in the top k, averaged over queries. When each query has exactly one relevant item, as in this chapter, it is simply the share of queries whose relevant item appears in the top k. For duplicate detection, it is precision and recall at a chosen similarity threshold. Comparing two or three embedding models on 100–200 labeled queries is often enough to see a clear winner, and it is far more informative than a public leaderboard.

## In Python

```python
import math


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine(a, b):
    na, nb = math.sqrt(dot(a, a)), math.sqrt(dot(b, b))
    return dot(a, b) / (na * nb) if na and nb else 0.0


def top_k(query, docs, k, score=cosine):
    ranked = sorted(docs.items(), key=lambda kv: score(query, kv[1]), reverse=True)
    return [name for name, _ in ranked[:k]]


docs = {"A": [3, 4], "B": [1, 0], "C": [0, 1]}
print(top_k([1, 0], docs, 2, score=dot))     # ['A', 'B']
print(top_k([1, 0], docs, 2, score=cosine))  # ['B', 'A']


def recall_at_k(queries, relevant, docs, k):  # one relevant document per query
    hits = sum(relevant[q] in top_k(vec, docs, k) for q, vec in queries.items())
    return hits / len(queries)


queries = {"q1": [0.9, 0.1], "q2": [0.1, 0.9]}
relevant = {"q1": "B", "q2": "C"}
print(recall_at_k(queries, relevant, docs, k=1))  # 1.0
```

## Common pitfalls

- **Mixing models.** Vectors from two different embedding models (or two versions of one) live in different spaces. Re-embed everything when you switch.
- **Wrong similarity function** for the model's training objective.
- **Topical similarity mistaken for answer equivalence.** Two policies for different regions are close in embedding space but are not interchangeable.
- **Truncated inputs.** Embedding models have a maximum input length. Text beyond it is silently ignored, so long tickets may be embedded from their greeting and signature alone.
- **No domain evaluation.** Public benchmarks rarely contain your product names, error codes or policy distinctions.

## Key takeaways

- Embeddings are dense learned vectors that place similar items close together, where “similar” is defined by the training objective.
- For normalized vectors, dot product, cosine and Euclidean distance give the same ranking. Otherwise magnitude matters.
- Use the similarity function the model was trained with.
- Evaluate embeddings on labeled examples from your own domain with the metric you will deploy.

## Check your understanding

1. Which ranking would you trust if magnitude mostly reflects document length?
2. Normalize (3, 4). What is its dot product with (1, 0) now?
3. Your embedding model ranks the Canadian refund policy first for a question about Australian refunds. Is the model broken? What would you do?
4. Why must you re-embed the whole index when upgrading the embedding model?

<details markdown="1">
<summary>Answers</summary>

1. Cosine similarity, because it removes magnitude and therefore length. Alternatively, normalize all vectors before indexing so that the dot product becomes cosine.
2. (0.6, 0.8), with dot product **0.6**, the same as its cosine.
3. Not necessarily. Topically, the two policies *are* very similar. Add region as metadata and filter on it (Chapter 8), or fine-tune the embedder with region-mismatched hard negatives (lesson 6.3). Then measure the fix on labeled queries.
4. The new model defines a different coordinate system. Comparing a new-model query vector with old-model document vectors is meaningless, even if the dimensions happen to match.

</details>

*Last reviewed: 2026-12-16*

**Next** → [6.2 Clustering and anomaly detection](clustering-and-anomaly-detection.md)
