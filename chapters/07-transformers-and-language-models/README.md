# Chapter 7 — Transformers and Language Models

Explain how a model generates a response one token at a time.

## Why this chapter matters

The support assistant in Part IV is built on a large language model. You will not train one, but every design decision, such as how much evidence fits, why replies are sometimes cut off, why a confident answer can be outdated, and what temperature to use, depends on how these models read and write text. This chapter opens the box: tokens in, attention in the middle, probabilities out, one token at a time.

## What you will be able to do

- Explain subword tokenization and budget a context window across instructions, history, evidence and output.
- Compute scaled dot-product attention with a causal mask, and explain why position must be added.
- Describe pretraining, instruction tuning and decoding, and choose decoding settings for a task.
- Count the parameters of a transformer block, and tell total from active parameters in a mixture-of-experts model.
- Decide when a ticket deserves a reasoning model, and budget tokens for images.

## Prerequisites

[Chapter 5](../05-deep-learning/README.md) on layers, softmax-style outputs and training loops, and [lesson 6.1](../06-representation-learning/embeddings-and-similarity.md) on embeddings.

## Table of contents

### [7.1 Tokenization and context](tokenization-and-context.md)

Tokenizers divide text into units from a vocabulary. The prompt, retrieved passages and generated output compete for space in a shared context window. Covers byte-pair encoding, token-count surprises, budgeting and trimming long conversations.

### [7.2 Attention and position](attention-and-position.md)

Each attention head compares a query with keys, scales the scores and applies softmax to weight the values. A causal mask prevents access to future tokens. Covers queries, keys and values, masking, multi-head attention, positional encodings and quadratic cost.

### [7.3 Pretraining and decoding](pretraining-and-decoding.md)

Next-token training rewards probability assigned to the observed continuation. During generation each selected token becomes part of the next input. Covers cross-entropy and perplexity, instruction and preference tuning, greedy decoding, temperature, top-k and top-p.

### [7.4 Transformer blocks and mixture of experts](transformer-blocks-and-experts.md)

A transformer block adds the output of attention and then of a feed-forward network to a running vector for each token. Mixture-of-experts models use only a few of many feed-forward networks per token. Covers residual connections, layer normalization, parameter counting, routing and load balancing.

### [7.5 Reasoning and multimodal models](reasoning-and-multimodal-models.md)

Reasoning models spend extra output tokens before they answer. Multimodal models turn images or audio into tokens beside the text. Covers reasoning cost, test-time compute, majority voting, image patches, cropping and verifying values read from images.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Token | A subword unit, the integer IDs a model actually reads |
| BPE | Byte-pair encoding, which builds a vocabulary by merging frequent pairs |
| Context window | Maximum tokens per request, including the output |
| Query / key / value | Vectors used by attention to score and mix information |
| Softmax | Turns scores into positive weights that sum to 1 |
| Causal mask | Hides future tokens during training and generation |
| Positional encoding | Adds word-order information to order-blind attention |
| Perplexity | exp(average next-token loss), lower is better |
| Temperature | Divides logits to sharpen (T < 1) or flatten (T > 1) the distribution |
| Top-p | Samples from the smallest set of tokens covering probability p |
| Residual connection | Adds a sublayer's output to its input instead of replacing it |
| Mixture of experts | Many feed-forward networks, of which a router picks a few per token |
| Active parameters | The parameters actually used to process one token |
| Reasoning tokens | Output tokens spent working on a problem before the answer |
| Image patch | A small square of pixels that becomes one vector in the sequence |

## The transformer in one picture

```
token IDs ──► embeddings + positions
                 │
                 ▼
        ┌───────────────────┐
        │  attention        │  ◄─ each token gathers from earlier tokens
        │  + dense layers   │  ◄─ applied to every position independently
        └───────────────────┘  × N layers (with residual connections and normalization)
                 │
                 ▼
     logits over the vocabulary ──► decoding ──► next token ──► appended, repeat
```

## Homework

[Practice remaining](homework/questions.md)

[Back to book](../../README.md)
