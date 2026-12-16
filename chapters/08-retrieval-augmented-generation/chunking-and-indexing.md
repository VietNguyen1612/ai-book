[Back to chapter](README.md) | [Back to book](../../README.md)

# 8.1 Chunking and indexing

Split a document where its meaning changes. Keep source ID, revision and section title with each passage so readers can check citations.

**Retrieval-augmented generation (RAG)** answers a question in two stages. First it retrieves relevant passages from your own documents. Then it asks the language model to answer using those passages. [Lesson 7.3](../07-transformers-and-language-models/pretraining-and-decoding.md) showed why this is necessary: the model's built-in knowledge is frozen, generic and sometimes wrong about *your* policies. Retrieval can only find what the index contains, in the form it was stored. This lesson covers the offline half: turning policy documents into well-formed, traceable, up-to-date passages.

## Learning objectives

After this lesson you can:

- describe the RAG pipeline from documents to a grounded answer;
- choose chunk boundaries and sizes that preserve meaning;
- attach the metadata needed for citations, filtering and updates;
- keep an index synchronized with changing source documents.

## The pipeline

```
 OFFLINE (indexing)                          ONLINE (per question)
 ─────────────────                          ──────────────────────
 policy documents                            customer question
      │ parse & clean                              │
      ▼                                            ▼
 chunks + metadata ──► embed ──► vector index ◄── embed query
      │                                            │  + keyword index
      └────────► keyword (BM25) index ◄────────────┤
                                                   ▼
                                       candidate passages (8.2)
                                                   ▼
                                       answer with citations (8.3)
```

## Why chunk at all

Documents are too long to embed or to put in the prompt whole. A 40-page refund policy may exceed an embedding model's input limit (lesson 6.1), and a single vector for 40 pages blurs every topic into one point. Retrieval works on **chunks**, passages small enough to be specific and large enough to be self-contained.

## Choosing boundaries

| Strategy | How | Strength | Weakness |
|---|---|---|---|
| Fixed size | Every N tokens, with some overlap | Simple and predictable | Cuts through sentences, tables and conditions |
| Structural | Along headings, sections, list items and table rows | Follows the author's organization | Sections vary wildly in length |
| Semantic | Split where adjacent sentences' embeddings diverge | Adapts to content | More complex and less predictable |

A sound default for policy documents: **split structurally, then cap the size**. Use the document's headings as primary boundaries. If a section exceeds a limit (say 300–500 tokens), split it at paragraph boundaries with a small overlap of one or two sentences, so that a condition stated at the end of one piece is not lost to the next.

### Keep context with the chunk

A chunk is read *in isolation* by both the retriever and the model. Prepend the information a reader would need:

```
[Refund Policy › Returns › Unopened items] (rev 2026-09, region: CA)
Unopened items may be returned within 30 days of delivery for a full refund.
```

The heading path tells both the embedder and the model *which* 30 days this is.

## Worked example

A table says 30 days and its heading says unopened items. Storing the row alone loses the condition. Include the heading in the indexed text and retain a link to the full table.

The source table:

> **Return windows — unopened items**
>
> | Product type | Window |
> |---|---|
> | Accessories | 30 days |
> | Devices | 14 days |

A naive chunker emits the row “Accessories | 30 days” as text. Retrieved for “Can I return my opened headphones?”, it suggests 30 days, but the condition “unopened” is gone, and opened items may have a different rule.

Better options:

1. **Row with context.** Index “Return windows — unopened items: Accessories — 30 days.” as the chunk text.
2. **Whole small table** as one chunk, with its heading, when the table fits comfortably.
3. **Pointer to the source.** Store `source_id`, `section` and an anchor to the full table in metadata, so that a reviewer (or the application) can show the complete table when this row is cited.

## Metadata

Every chunk should carry fields that serve three purposes:

| Field | Example | Used for |
|---|---|---|
| `source_id` | `refund-policy` | Citations, grouping chunks by document |
| `revision` | `2026-09` | Showing which version was used, replacing old versions |
| `section_path` | `Returns › Unopened items` | Context, citations |
| `region`, `product` | `CA`, `accessories` | Filtering before or after retrieval |
| `effective_from` / `effective_to` | `2026-09-01` / — | Answering with the policy in force on a given date |
| `chunk_id` | `refund-policy#returns-unopened-0` | Stable identity across re-indexing |

Filters on metadata are often more reliable than hoping the embedding captures a distinction. Retrieving only `region = CA` passages for a Canadian customer removes the regional confusion from lesson 6.3 entirely.

## Keeping the index fresh

Policies change. An index that still serves last year's return window is worse than none, because it produces confident, cited, wrong answers.

- **Upsert by stable ID.** When a document changes, re-chunk it and replace all chunks with that `source_id`. Delete chunks that no longer exist instead of leaving orphans.
- **Version the index.** Record which document revisions and which embedding model built it (Chapter 11).
- **Keep history when needed.** If you must answer “what was the policy when I ordered in August?”, keep old revisions with `effective_to` dates and filter by date, rather than deleting them.
- **Monitor.** Alert when a source document changes but its chunks have not been re-indexed within a set time.

## In Python

```python
import re


def chunk_markdown(doc_id, revision, text, max_words=60):
    chunks, path = [], []
    for block in re.split(r"\n(?=#)", text.strip()):
        heading, _, body = block.partition("\n")
        level = len(heading) - len(heading.lstrip("#"))
        path = path[: level - 1] + [heading.lstrip("# ").strip()]
        words = body.split()
        for i in range(0, max(len(words), 1), max_words):
            piece = " ".join(words[i:i + max_words])
            if piece:
                chunks.append({
                    "chunk_id": f"{doc_id}#{len(chunks)}",
                    "source_id": doc_id,
                    "revision": revision,
                    "section_path": " › ".join(path),
                    "text": f"[{' › '.join(path)}] {piece}",
                })
    return chunks


policy = """# Refund Policy
General terms apply to all purchases.
## Unopened items
Unopened items may be returned within 30 days of delivery.
## Opened items
Opened items may be returned within 14 days if defective."""

for c in chunk_markdown("refund-policy", "2026-09", policy):
    print(c["chunk_id"], "|", c["text"])
```

## Common pitfalls

- **Chunks without context**: a row, a bullet or a pronoun-heavy paragraph that means nothing alone.
- **Chunks that are too large**: one vector for many topics, and long passages crowd the context window.
- **Lost structure from PDF or HTML parsing**: headers, footers and navigation text mixed into chunks, and tables flattened into word salad. Inspect parsed output before indexing.
- **No revision metadata**, so you cannot tell which version an answer came from.
- **Stale chunks** left after documents change or are deleted.

## Key takeaways

- RAG retrieves passages from your documents and asks the model to answer from them.
- Chunk along the document's structure, cap the size, and prepend the heading path so that each chunk stands alone.
- Attach source, revision, section and filterable metadata to every chunk.
- Treat the index as a versioned artifact, and replace or retire chunks when sources change.

## Check your understanding

1. How would you replace the old passages after a policy update?
2. Why might a 2,000-token chunk retrieve worse than four 500-token chunks, even though it contains the same text?
3. A customer asks about an order placed before a policy change. What metadata lets you answer with the right version?
4. Give an example of a distinction better handled by a metadata filter than by embeddings.

<details markdown="1">
<summary>Answers</summary>

1. Re-chunk the new revision, then in one operation delete every chunk with that `source_id` (or mark it with `effective_to`, if you need history) and insert the new chunks. Verify by querying for a phrase that changed, and record the new index version.
2. Its single embedding averages several topics, so it matches none of them strongly. When it is retrieved, it also spends much of the context budget on irrelevant text.
3. `effective_from` and `effective_to` (plus `revision`). Filter to the revision in force on the order date.
4. Region, product line, language or customer tier. These are exact attributes known from the ticket, and embeddings may treat them as nearly identical (lesson 6.3).

</details>

*Last reviewed: 2026-12-16*

**Next** → [8.2 Hybrid retrieval and reranking](hybrid-retrieval-and-reranking.md)
