[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 8 lab — Retrieval-Augmented Generation

This lab has a short Python exercise, a retrieval-evaluation problem set and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `hit_at_k(ranked, relevant, k)` in [hw_hit_at_k.py](hw_hit_at_k.py). Return whether any of the first k IDs appears in relevant. Assume k is nonnegative.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/08-retrieval-augmented-generation/homework/hw_hit_at_k.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- `k = 0` always returns `False`.
- `k` larger than the list length simply checks the whole list.
- `relevant` may be a list or a set. Membership works for both.
- The function returns a real `bool`.

### Hints

<details markdown="1">
<summary>Hint</summary>

Slicing `ranked[:k]` never raises, even when k exceeds the length. Combine it with `any(...)`.

</details>

### Stretch goals

1. Write `hit_rate_at_k(results, k)` that averages `hit_at_k` over a list of `(ranked, relevant)` pairs. Then write `recall_at_k(results, k)` and find an input where the two differ.
2. Write `reciprocal_rank(ranked, relevant)` and `mrr(results)`.
3. Write `rrf(rankings, k=60)` and check it against the worked example in [lesson 8.2](../hybrid-retrieval-and-reranking.md).

## Retrieval-evaluation problems

Four labeled questions, with the top 5 retrieved chunk IDs for each. Every question has exactly one relevant chunk, so recall@k and hit rate@k are the same here:

| Question | Ranked results | Relevant |
|---|---|---|
| Q1 | c4, c1, c9, c2, c7 | c1 |
| Q2 | c3, c8, c5, c6, c2 | c6 |
| Q3 | c2, c7, c1, c4, c3 | c2 |
| Q4 | c5, c9, c8, c3, c1 | c4 |

1. Compute recall@1, recall@3 and recall@5.
2. Compute the MRR over the four questions.
3. Q4's relevant chunk was never retrieved. List two possible causes and how you would tell them apart.
4. If only the top 3 chunks go into the prompt, which questions can the model answer from evidence?

<details markdown="1">
<summary>Answers</summary>

1. Recall@1: only Q3, so **0.25**. Recall@3: Q1 and Q3, so **0.50**. Recall@5: Q1, Q2 and Q3, so **0.75**.
2. Reciprocal ranks are 1/2, 1/4, 1 and 0. MRR = 1.75 / 4 = **0.4375**.
3. Missing or stale documentation (c4 is not in the index, or is an outdated version), or a retrieval failure (c4 exists but neither retriever ranked it in the pool, perhaps because of a vocabulary mismatch or a metadata filter that wrongly excluded it). Search the index directly for c4 and for the expected phrase to tell them apart.
4. Q1 and Q3. Q2's evidence exists at rank 4 but does not make the cut, and Q4 has no evidence. The system should abstain on both.

</details>

## Design exercise

Ground a draft response in the right version of a support policy. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Index.** How you chunk one real-looking policy, and the metadata on each chunk.
2. **Retrieval.** Retrievers, filters, candidate pool size and final k.
3. **Answer format.** How citations appear and what your code checks before a draft is shown to an agent.
4. **A concrete ticket** and the passages it should retrieve, including the policy revision in force on the order date.
5. **Failure case.** For example, two revisions are both marked current after a botched update. What does your system do, and which check catches it?

**Next** → [9.1 Prompt design and structured outputs](../../09-ai-applications-and-agents/prompt-design-and-structured-outputs.md)
