[Back to chapter](README.md) | [Back to book](../../README.md)

# 8.2 Hybrid retrieval and reranking

Lexical retrieval matches identifiers precisely. Vector retrieval can find paraphrases. Reciprocal rank fusion combines ordered lists without assuming comparable raw scores.

Customers write “error E-4012 when paying” and they write “the money thing keeps failing”. The first needs exact matching on an identifier. The second needs semantic matching. No single retriever is best at both, so production systems usually combine them, then spend more compute on a small set of candidates to put the best passages first. This lesson builds that pipeline and shows how to measure each stage.

## Learning objectives

After this lesson you can:

- explain how BM25 scores documents and when it beats embeddings, and the reverse;
- fuse ranked lists with reciprocal rank fusion and compute fused scores by hand;
- describe a cross-encoder reranker and why it runs on a small candidate pool;
- evaluate retrieval with hit rate@k, recall@k and MRR, stage by stage.

## Lexical retrieval: BM25

**BM25** scores a document by the query terms it contains, weighting each term by:

- **term frequency** in the document, with diminishing returns, since the tenth mention adds less than the first;
- **inverse document frequency (IDF)**, so rare terms such as “E-4012” count far more than common ones such as “payment”;
- **length normalization**, so long documents do not win just by containing more words.

BM25 needs no training, is fast with an inverted index, and is excellent for identifiers, error codes, product names and exact phrases. It fails on paraphrases and synonyms, because “money back” never matches “refund”.

## Dense retrieval

Dense retrieval embeds the query and the chunks (lesson 6.1) and returns the nearest chunks. It handles paraphrases and vague descriptions well. It struggles with rare identifiers that the embedding model treats as noise, with exact numbers, and with negation.

| Query | BM25 | Dense |
|---|---|---|
| “error E-4012 on checkout” | ✓ exact code | ✗ may return generic payment errors |
| “I want my money back” | ✗ no shared words with “refund policy” | ✓ |
| “SKU 88-120 warranty” | ✓ | ✗ often |
| “the app freezes after I log in” | partial | ✓ |

## Combining lists: reciprocal rank fusion

BM25 scores (unbounded, around 0–30) and cosine similarities (−1 to 1) are on different scales, so adding them is meaningless without careful normalization. **Reciprocal rank fusion (RRF)** ignores raw scores and uses only ranks:

```
RRF(d) = Σ over lists  1 / (k + rank_list(d))
```

with a smoothing constant k, commonly 60. A document absent from a list contributes nothing from that list. Documents ranked well in several lists rise to the top.

## Worked example

With a smoothing constant of 60, a passage ranked second in both lists receives 2/62. A passage ranked first in only one list receives 1/61. Rerank a small candidate pool using the complete question and passage.

Compute the fused scores for four passages:

| Passage | BM25 rank | Dense rank | RRF score |
|---|---|---|---|
| P1 | 1 | — | 1/61 ≈ 0.01639 |
| P2 | 2 | 2 | 1/62 + 1/62 = 2/62 ≈ 0.03226 |
| P3 | — | 1 | 1/61 ≈ 0.01639 |
| P4 | 3 | 3 | 2/63 ≈ 0.03175 |

Fused order: **P2, P4**, then P1 and P3 tied. Agreement between retrievers beats a single first place. The constant k controls how much top ranks dominate. With k = 0, rank 1 would score 1 and rank 2 would score 0.5, a much steeper curve.

## Reranking

Both retrievers above are **bi-encoders** in spirit: query and documents are scored separately, which is fast but shallow. A **cross-encoder reranker** reads the query and one passage *together* through a transformer and outputs a relevance score. It can notice that “opened headphones” conflicts with a passage about “unopened items”, which an embedding comparison easily misses.

Cross-encoders are too slow to run over the whole index, so the standard pattern is:

```
BM25 top 50  ─┐
              ├─► RRF ─► top 30 candidates ─► cross-encoder rerank ─► top 5 to the prompt
dense top 50 ─┘
```

The candidate pool size is a trade-off. A bigger pool raises the chance that the right passage is present, at the cost of more reranker latency.

## Evaluating retrieval

Label a set of real questions with their relevant chunk IDs, then measure at each stage:

- **Hit rate@k**: the fraction of questions with *at least one* relevant chunk in the top k. Use it when a single good chunk is enough to answer.
- **Recall@k**: for each question, the fraction of its relevant chunks in the top k, averaged over questions. Use it when an answer needs several chunks, such as a rule and its exception.
- **MRR (mean reciprocal rank)**: the average of 1 / rank of the first relevant chunk, which rewards putting it first.
- **Precision@k**: the fraction of the top k that is relevant, which shows how much of the prompt is spent on noise.

If every question has exactly one relevant chunk, hit rate@k and recall@k are the same number. If some have several, hit rate is the more forgiving of the two, so say which one you report. Measure at the candidate-pool size (did we find it at all?) and at the prompt size (did it make the cut?).

Stage-wise numbers tell you where to invest. If recall@50 is 0.98 but recall@5 after reranking is 0.70, improve the reranker. If recall@50 is 0.75, no reranker can help: fix chunking, add synonyms, or adjust the retrievers.

## In Python

```python
from collections import defaultdict


def rrf(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


bm25 = ["P1", "P2", "P4"]
dense = ["P3", "P2", "P4"]
for doc, score in rrf([bm25, dense]):
    print(doc, round(score, 5))


def hit_at_k(ranked, relevant, k):
    return any(d in relevant for d in ranked[:k])


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


# The answer needs both the rule (P4) and its exception (P7).
print(hit_at_k(["P2", "P4", "P1"], {"P4", "P7"}, 3))     # True
print(recall_at_k(["P2", "P4", "P1"], {"P4", "P7"}, 3))  # 0.5


def mrr(results):
    """results: list of (ranked_ids, relevant_set)."""
    total = 0.0
    for ranked, relevant in results:
        for rank, d in enumerate(ranked, start=1):
            if d in relevant:
                total += 1 / rank
                break
    return total / len(results)


evals = [(["P2", "P4", "P1"], {"P4"}), (["P3", "P1"], {"P3"}), (["P1"], {"P9"})]
print(round(mrr(evals), 3))  # (1/2 + 1 + 0) / 3 = 0.5
```

## Common pitfalls

- **Adding raw scores** from different retrievers without normalization.
- **Evaluating only the final answer.** Without retrieval metrics, you cannot tell whether a bad answer came from missing evidence or misread evidence (lesson 8.3).
- **A candidate pool that is too small.** The reranker can only reorder what it receives.
- **Ignoring metadata filters.** Apply region, product and date filters before fusion, not after the model answers.
- **Tokenizing identifiers badly.** If BM25 splits “E-4012” into “E” and “4012”, exact-code matching weakens. Check the analyzer.

## Key takeaways

- BM25 excels at exact terms and identifiers. Dense retrieval excels at paraphrases. Hybrid retrieval gets both.
- Reciprocal rank fusion combines ranked lists using ranks only, rewarding agreement.
- Cross-encoder rerankers read query and passage together and run on a small candidate pool.
- Measure hit rate or recall at the pool size and at the prompt size to find which stage is failing.

## Check your understanding

1. Can a reranker recover a document missing from the candidate pool?
2. With k = 60, compute the RRF score of a passage ranked 1st in BM25 and 10th in dense retrieval. Does it beat P2 from the worked example?
3. Recall@50 is 0.95 and recall@5 is 0.60. Which stage would you improve first?
4. Why might BM25 outperform a strong embedding model on a query containing an order number?

<details markdown="1">
<summary>Answers</summary>

1. No. The reranker only reorders the candidates it receives. If the right passage was not retrieved, it cannot appear. Improve recall at the candidate stage first.
2. 1/61 + 1/70 ≈ 0.01639 + 0.01429 = **0.03068**, slightly below P2's 0.03226. Consistent second places beat one first and one tenth place.
3. The reranking (or ordering) stage. The right passage is usually in the pool but not in the top 5. A better reranker or a larger final k would help.
4. An order number is a rare, exact token. BM25's IDF weighting makes it dominant, while an embedding model may map arbitrary digit strings to similar, uninformative vectors.

</details>

*Last reviewed: 2026-12-24*

**Next** → [8.3 Evidence and abstention](evidence-and-abstention.md)
