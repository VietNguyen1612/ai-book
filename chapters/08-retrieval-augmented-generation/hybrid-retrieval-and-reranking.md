[Back to chapter](README.md) | [Back to book](../../README.md)

# 8.2 Hybrid retrieval and reranking

Lexical retrieval matches identifiers precisely. Vector retrieval can find paraphrases. Reciprocal rank fusion combines ordered lists without assuming comparable raw scores.

## Worked example

With a smoothing constant of 60, a passage ranked second in both lists receives 2/62. A passage ranked first in only one list receives 1/61. Rerank a small candidate pool using the complete question and passage.

## Check your understanding

Can a reranker recover a document missing from the candidate pool?

*Last reviewed: 2026-12-16*

**Next** → [8.3 Evidence and abstention](evidence-and-abstention.md)
