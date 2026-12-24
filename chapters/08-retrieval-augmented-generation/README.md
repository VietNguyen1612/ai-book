# Chapter 8 — Retrieval-Augmented Generation

Ground a draft response in the right version of a support policy.

## Why this chapter matters

A language model alone does not know your current refund window, your regional exceptions or last week's policy change. Retrieval-augmented generation (RAG) fixes that by fetching the relevant policy text at request time and asking the model to answer from it. Done carelessly, RAG produces answers with real-looking citations that are wrong, outdated or about the wrong region. This chapter builds the pipeline stage by stage, from documents to an answer or a reasoned abstention, with a way to measure each stage.

## What you will be able to do

- Chunk documents along their structure, with the metadata needed for citations, filtering and updates.
- Combine lexical and vector retrieval with reciprocal rank fusion, rerank candidates, and measure recall at each stage.
- Verify that answers are faithful to and covered by their evidence, and abstain with a useful hand-off when they are not.

## Prerequisites

[Chapter 6](../06-representation-learning/README.md) on embeddings and similarity, [Chapter 7](../07-transformers-and-language-models/README.md) on context windows and decoding, and [lesson 4.1](../04-evaluation-and-experiment-design/precision-and-recall.md) on precision and recall.

## Table of contents

### [8.1 Chunking and indexing](chunking-and-indexing.md)

Split a document where its meaning changes. Keep source ID, revision and section title with each passage so readers can check citations. Covers the RAG pipeline, chunking strategies, metadata and keeping the index fresh.

### [8.2 Hybrid retrieval and reranking](hybrid-retrieval-and-reranking.md)

Lexical retrieval matches identifiers precisely. Vector retrieval can find paraphrases. Reciprocal rank fusion combines ordered lists without assuming comparable raw scores. Covers BM25, dense retrieval, RRF, cross-encoder reranking, hit rate@k, recall@k and MRR.

### [8.3 Evidence and abstention](evidence-and-abstention.md)

Measure retrieval separately from answer quality. Check whether each factual claim follows from the cited version and whether the evidence covers the question. Covers relevance, sufficiency and faithfulness, citation checks, abstention triggers and failure diagnosis.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| RAG | Retrieve relevant passages, then generate an answer from them |
| Chunk | A self-contained passage that is indexed and retrieved as a unit |
| Metadata filter | Restricting retrieval by exact attributes such as region or date |
| BM25 | Lexical ranking by term frequency, rarity and length |
| Dense retrieval | Ranking by embedding similarity |
| Reciprocal rank fusion | Combining ranked lists by summing 1 / (k + rank) |
| Cross-encoder | Model that scores a query and a passage read together |
| Hit rate@k | Share of questions with at least one relevant chunk in the top k |
| Recall@k | Share of a question's relevant chunks found in the top k, averaged over questions |
| Faithfulness | Every claim follows from the cited evidence |
| Sufficiency | The evidence covers what the question asks |
| Abstention | Declining to answer automatically and routing to a better path |

## The pipeline at a glance

| Stage | Main decision | Metric |
|---|---|---|
| Indexing | Chunk boundaries, metadata, freshness | Spot checks of chunks, staleness alerts |
| Candidate retrieval | Retrievers, filters, pool size | Recall@pool |
| Reranking | Reranker model, final k | Recall@k, MRR |
| Generation | Prompt, citation format | Faithfulness, citation validity |
| Decision | Abstention triggers | Coverage, false-answer rate |

## Homework

[Practice hit at k](homework/questions.md)

[Back to book](../../README.md)
