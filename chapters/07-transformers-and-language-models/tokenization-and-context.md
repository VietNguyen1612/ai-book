[Back to chapter](README.md) | [Back to book](../../README.md)

# 7.1 Tokenization and context

Tokenizers divide text into units from a vocabulary. The prompt, retrieved passages and generated output compete for space in a shared context window.

A language model never sees characters or words. It sees a sequence of integer **token IDs**, and it can only attend to a fixed number of them at once. Tokenization therefore sets the cost of every request, the amount of evidence you can include, and some surprising failure modes with numbers, rare names and non-English text. This lesson explains how tokenizers work and how to budget a context window.

## Learning objectives

After this lesson you can:

- explain how subword tokenizers such as byte-pair encoding build a vocabulary;
- predict where tokenization makes text expensive or awkward for a model;
- budget a context window across instructions, history, evidence and output;
- choose what to keep when a conversation outgrows the window.

## Why subwords

There are three ways to cut text into units:

| Unit | Vocabulary size | Problem |
|---|---|---|
| Characters | ~100s | Sequences become very long, so they are slow and hard to model |
| Words | Millions | Typos, product codes and new words are unknown |
| **Subwords** | ~30k–250k | A balance: common words are one token, rare ones are split into pieces |

**Byte-pair encoding (BPE)** builds a subword vocabulary by starting from bytes or characters and repeatedly merging the most frequent adjacent pair into a new token. After many merges, frequent words such as “refund” become single tokens, while a rare word such as “unrefundable” may split into `un`, `ref`, `und`, `able`. Because the base units are bytes, *any* string can be encoded. Nothing is ever “out of vocabulary”.

### A toy merge

Training text: `low lower lowest`. Start with characters, then:

1. The most frequent pair is `l o` → merge into `lo`.
2. The most frequent pair is now `lo w` → merge into `low`.
3. Now `low` is one token, and `lower` = `low` + `e` + `r` until more merges happen.

Real tokenizers run tens of thousands of such merges over huge corpora, and the resulting vocabulary reflects that corpus.

## Consequences you will notice

- **Token count ≠ word count.** English prose averages roughly 1.3 tokens per word with common tokenizers. Code, URLs, order numbers and many non-English languages use more tokens per word, sometimes several times more. Cost and context use scale with tokens.
- **Numbers split oddly.** “123456” may become `123` `456`. Models can still handle arithmetic, but digit-level tasks such as checking an order number are less reliable than you might expect.
- **Leading spaces matter.** `" refund"` and `"refund"` are often different tokens.
- **Each model has its own tokenizer.** Counts from one model's tokenizer do not transfer to another's.

## The context window

The **context window** is the maximum number of tokens the model processes in one request, *including the tokens it generates*. For an assistant, everything competes for that space:

```
┌───────────────────────────── context window ─────────────────────────────┐
│ system instructions │ conversation history │ retrieved evidence │ output │
└──────────────────────────────────────────────────────────────────────────┘
```

Longer contexts also cost more and can be slower, and models do not use every position equally well. Information buried in the middle of a very long context is sometimes used less reliably than information near the start or end. More evidence is not automatically better.

## Worked example

With an 8,000-token window, 1,200 tokens of instructions and history plus 800 reserved for output leave 6,000 for evidence before formatting overhead. Measure the final serialized prompt with the deployed tokenizer.

Step by step:

1. **Fixed costs.** System instructions take 700 tokens and the conversation so far takes 500, for **1,200** in total.
2. **Output reserve.** The longest acceptable reply is about 600 words. At roughly 1.3 tokens per word, that is about 780, rounded to **800**.
3. **Evidence budget.** 8,000 − 1,200 − 800 = **6,000** tokens.
4. **Formatting overhead.** Each passage is wrapped with a source ID, a title and delimiters, perhaps 30 tokens per passage. Chat formats add special tokens per message. With 10 passages, budget about 300 tokens of overhead, leaving about 5,700 for passage text.
5. **Measure, do not estimate.** Serialize the exact prompt the application will send, including templates, and count it with the deployed model's tokenizer. Fail safely (drop the lowest-ranked passage) rather than letting the provider truncate or reject the request.

## Managing long conversations

When history grows past its budget, choose deliberately what survives:

- **Always keep** the system instructions, the customer's original request, and facts the customer has stated (account region, order date).
- **Summarize** older turns into a short running summary that names those facts explicitly.
- **Drop** pleasantries, superseded drafts and tool outputs that have been incorporated into later steps.
- **Keep the most recent turns** verbatim, because they carry the current question.

Lesson 9.4 extends these rules to agents, whose context grows with every tool call. Record what was dropped or summarized. When a reply goes wrong, you need to know what the model actually saw.

## In Python

```python
from collections import Counter


def bpe_merges(words, steps):
    """Learn `steps` BPE merges from a list of words."""
    seqs = [list(w) for w in words]
    merges = []
    for _ in range(steps):
        pairs = Counter(p for s in seqs for p in zip(s, s[1:]))
        if not pairs:
            break
        (a, b), _ = pairs.most_common(1)[0]
        merges.append(a + b)
        new_seqs = []
        for s in seqs:
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            new_seqs.append(out)
        seqs = new_seqs
    return merges, seqs


merges, seqs = bpe_merges(["low", "lower", "lowest", "low"], steps=3)
print(merges)   # ['lo', 'low', 'lowe']
print(seqs)


def evidence_budget(window, fixed, reserve, passages, overhead_each=30):
    return max(0, window - fixed - reserve - passages * overhead_each)


print(evidence_budget(8000, 1200, 800, passages=0))   # 6000
print(evidence_budget(8000, 1200, 800, passages=10))  # 5700
```

For real counts, use the tokenizer that ships with your model (for example, the `tiktoken` library for some models, `transformers` tokenizers for open models, or the provider's token-counting endpoint).

## Common pitfalls

- **Counting words or characters** instead of tokens.
- **Forgetting the output reserve.** If the prompt fills the window, the reply is cut off mid-sentence.
- **Using another model's tokenizer** to estimate counts.
- **Silent truncation.** Some libraries cut prompts from the start or end without warning, which can remove the instructions or the question.
- **Assuming non-English text costs the same.** Budget per language from measurements.

## Key takeaways

- Models operate on subword token IDs. BPE merges frequent pairs into a vocabulary that covers any text.
- Costs and limits are in tokens, and token-per-word ratios vary by language and content.
- Instructions, history, evidence and output share one window. Reserve output space and measure the final serialized prompt.
- Trim long conversations deliberately: keep instructions, key facts and recent turns, and summarize the rest.

## Check your understanding

1. Which messages should survive when a long conversation reaches the limit?
2. A 16,000-token window holds 2,000 tokens of instructions, 3,000 of history and a 1,000-token output reserve. Passages average 450 tokens plus 30 of overhead. How many fit?
3. Why can a tokenizer encode any string even though its vocabulary is finite?
4. Your French-language tickets cost 40% more per request than English ones. Why might that be?

<details markdown="1">
<summary>Answers</summary>

1. The system instructions, the customer's original request, explicitly stated facts (ideally in a running summary) and the most recent turns. Pleasantries, superseded drafts and stale tool outputs should go first.
2. Remaining: 16,000 − 2,000 − 3,000 − 1,000 = 10,000. Each passage costs 480, so ⌊10,000 / 480⌋ = **20** passages.
3. Its base units are bytes (or characters with a byte fallback). Any text can be written as a sequence of base units, and merges only make common sequences shorter.
4. The tokenizer was trained mostly on English, so French words are split into more pieces on average. Token count, and therefore cost and context use, is higher for the same content.

</details>

*Last reviewed: 2026-12-16*

**Next** → [7.2 Attention and position](attention-and-position.md)
