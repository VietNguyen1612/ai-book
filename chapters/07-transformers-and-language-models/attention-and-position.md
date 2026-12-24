[Back to chapter](README.md) | [Back to book](../../README.md)

# 7.2 Attention and position

Each attention head compares a query with keys, scales the scores and applies softmax to weight the values. A causal mask prevents access to future tokens.

**Attention** is the operation that lets each token in a sequence gather information from other tokens. In “the charge on my card was refunded but then charged again”, understanding the final “charged” requires looking back at “refunded” and “card”. A transformer is, at its core, layers of attention interleaved with the dense layers from Chapter 5. This lesson works through attention with numbers small enough to compute by hand.

## Learning objectives

After this lesson you can:

- explain queries, keys and values, and compute scaled dot-product attention by hand;
- apply softmax and a causal mask;
- describe multi-head attention and why heads can specialize;
- explain why transformers need positional information and how it is added.

## Queries, keys and values

For each token, the layer computes three vectors by multiplying the token's representation by three learned matrices:

- a **query** q: what this token is looking for;
- a **key** k: what this token offers to others looking;
- a **value** v: the information this token passes on if attended to.

Attention for one token then has three steps:

1. **Score** every allowed token: sᵢ = q · kᵢ / √d, where d is the key dimension. Dividing by √d keeps scores from growing with dimension, which would make softmax too peaky and gradients tiny.
2. **Normalize** with **softmax**: wᵢ = exp(sᵢ) / Σⱼ exp(sⱼ). The weights are positive and sum to 1.
3. **Mix** the values: output = Σᵢ wᵢ vᵢ.

In matrix form for a whole sequence: `Attention(Q, K, V) = softmax(Q Kᵀ / √d) V`, with Q, K and V of shape `(sequence_length, d)`.

## The causal mask

A model that generates text left to right must not peek at future tokens during training, or it would learn to copy the answer. A **causal mask** sets the score for every future position to −∞ before the softmax, so its weight becomes exp(−∞) = 0. Token 3 can attend to tokens 1, 2 and 3, and never to token 4.

```
           keys →   t1    t2    t3    t4
query t1          [  ✓     −∞    −∞    −∞ ]
query t2          [  ✓     ✓     −∞    −∞ ]
query t3          [  ✓     ✓     ✓     −∞ ]
query t4          [  ✓     ✓     ✓     ✓  ]
```

Encoder models used for embeddings and classification (lesson 6.1) usually have no causal mask: every token sees the whole input.

## Worked example

For two allowed scores 0 and ln(3), exponentiation yields 1 and 3. The normalized weights are 0.25 and 0.75. With scalar values 4 and 8, the weighted result is 7. Positional information helps distinguish payment before delivery from delivery before payment.

Step by step:

| Token | Scaled score s | exp(s) | Weight | Value | Weight × value |
|---|---|---|---|---|---|
| 1 | 0 | 1 | 1/4 = 0.25 | 4 | 1 |
| 2 | ln 3 ≈ 1.10 | 3 | 3/4 = 0.75 | 8 | 6 |
| **Sum** | | 4 | 1.00 | | **7** |

The output, 7, lies between the two values and leans toward the token with the higher score. Real values are vectors, and the same weights mix each coordinate.

### Computing the scores from vectors

Where do 0 and ln 3 come from? Suppose d = 2, the query is q = (0.78, 0.78) and the keys are k₁ = (1, −1) and k₂ = (1, 1). Then q · k₁ = 0 and q · k₂ = 1.56, and dividing by √2 gives 0 and about 1.10 ≈ ln 3. The query “looks for” the direction that key 2 points in.

## Multi-head attention

A single head produces one weighting per token. **Multi-head attention** runs several heads in parallel, each with its own query, key and value matrices and a smaller dimension, then concatenates their outputs and applies a dense layer. Different heads can learn different relations. In trained models, some heads track the previous token, some link pronouns to nouns, and some connect a question word to the relevant noun. A model with dimension 768 might use 12 heads of dimension 64.

## Position

Attention without a mask is **order-blind**. Shuffle the tokens and each token gets the same set of scores, just in a different order, so its output does not change. A causal mask adds a weak hint, because each token sees only what came before it, but within a layer those earlier tokens are still an unordered set. But “payment failed after delivery” and “delivery failed after payment” describe different problems. Transformers add positional information in one of several ways:

- **Learned absolute embeddings.** A vector for each position (1, 2, 3, …) is added to the token embedding. They are simple, but limited to the trained maximum length.
- **Sinusoidal encodings.** Fixed sine and cosine patterns of different frequencies, added to embeddings.
- **Rotary position embeddings (RoPE).** Query and key vectors are rotated by an angle proportional to their position, so q · k depends on the *relative* distance between tokens. This is widely used in current language models, and it can be extended to longer contexts with care.

## Cost

Every token scores every allowed token, so attention costs grow with the **square** of sequence length: doubling the context roughly quadruples the attention computation. This is one reason long contexts are slower and more expensive (lesson 7.1), and why serving systems cache keys and values (Chapter 11).

## In Python

```python
import math


def softmax(scores):
    m = max(s for s in scores if s != float("-inf"))
    exps = [math.exp(s - m) if s != float("-inf") else 0.0 for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def attend(q, keys, values, causal_upto=None):
    d = len(q)
    scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(d) for k in keys]
    if causal_upto is not None:  # mask positions after causal_upto
        scores = [s if i <= causal_upto else float("-inf")
                  for i, s in enumerate(scores)]
    weights = softmax(scores)
    dim = len(values[0])
    return [sum(w * v[j] for w, v in zip(weights, values)) for j in range(dim)], weights


# The worked example with scalar values.
out, w = attend(q=[0.78, 0.78], keys=[[1, -1], [1, 1]], values=[[4], [8]])
print([round(x, 2) for x in w], round(out[0], 2))   # [0.25, 0.75] 7.0

# The same query at position 0 with a causal mask: only token 0 is visible.
out, w = attend(q=[0.78, 0.78], keys=[[1, -1], [1, 1]], values=[[4], [8]],
                causal_upto=0)
print(w, out)                                       # [1.0, 0.0] [4.0]
```

## Common pitfalls

- **Forgetting the √d scaling.** Softmax saturates, one token gets almost all the weight, and gradients vanish.
- **Masking after softmax.** Zeroing weights after normalization leaves them summing to less than 1. Mask the scores with −∞ before the softmax.
- **Reading attention weights as explanations.** High attention to a token does not prove that the token caused the output. Treat attention maps as hints.
- **Ignoring the quadratic cost** when planning context lengths.

## Key takeaways

- Attention scores each allowed key against a query, normalizes with softmax and returns a weighted mix of values.
- Scores are scaled by √d, and causal masks set future scores to −∞ before softmax.
- Multiple heads learn different relationships in parallel.
- Unmasked attention is order-blind, and a causal mask gives only a weak hint of order. Positional information, often rotary, supplies word order.

## Check your understanding

1. What does the head return if the second token is masked?
2. Three tokens have scaled scores 0, 0 and ln 2, with values 3, 6 and 9. What is the output?
3. Why must the mask be applied before the softmax rather than after?
4. Without positional information, could an attention layer with no mask distinguish “refund then cancel” from “cancel then refund”? Does a causal mask change the answer?

<details markdown="1">
<summary>Answers</summary>

1. All the weight goes to the first token (exp(−∞) = 0), so the output is that token's value, **4**.
2. exp values are 1, 1 and 2, summing to 4. The weights are 0.25, 0.25 and 0.5. Output = 0.75 + 1.5 + 4.5 = **6.75**.
3. Softmax normalizes over all inputs. If future scores are present, they take some of the probability mass. Zeroing them afterwards leaves the remaining weights summing to less than 1 and still shaped by future tokens.
4. Without a mask, no. Each token produces the same set of query–key scores in either order, so its output is the same in both sentences. With a causal mask, partly. “Refund” sees only itself in the first sentence but all three words in the second, so its output changes. Even so, each token treats the words before it as an unordered set within that layer. Positional information makes order and distance explicit.

</details>

*Last reviewed: 2026-12-24*

**Next** → [7.3 Pretraining and decoding](pretraining-and-decoding.md)
