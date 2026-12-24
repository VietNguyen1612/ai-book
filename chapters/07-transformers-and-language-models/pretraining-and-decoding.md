[Back to chapter](README.md) | [Back to book](../../README.md)

# 7.3 Pretraining and decoding

Next-token training rewards probability assigned to the observed continuation. During generation each selected token becomes part of the next input.

A language model is trained to do one thing: given the tokens so far, assign probabilities to the next token. Everything else, from answering questions to drafting support replies, emerges from that objective plus later rounds of tuning. **Decoding** is the procedure that turns those probabilities into text. This lesson covers both halves and explains why fluent output can still be wrong.

## Learning objectives

After this lesson you can:

- describe the next-token objective and compute its loss and perplexity for a tiny example;
- outline the stages from pretraining to an instruction-following assistant;
- apply temperature, top-k and top-p sampling to a distribution by hand;
- explain why decoding settings change style and variability but not knowledge.

## The next-token objective

During **pretraining**, the model reads enormous amounts of text. At every position it outputs a probability distribution over the vocabulary for the next token, and the loss is the negative log-probability of the token that actually came next:

```
loss = −(1/T) Σₜ log p(tokenₜ | token₁ … tokenₜ₋₁)
```

This is the cross-entropy from lesson 3.2, with tens of thousands of classes. Thanks to the causal mask (lesson 7.2), one forward pass computes the loss at every position of a sequence in parallel.

**Perplexity** is exp(loss). It can be read as “the model is, on average, as uncertain as choosing uniformly among this many tokens”. Lower is better.

### A tiny example

For the continuation “refund issued” after some context, suppose the model assigns p(“refund”) = 0.5 and then p(“issued” | …refund) = 0.25. Loss = −(ln 0.5 + ln 0.25) / 2 = (0.693 + 1.386) / 2 ≈ 1.04, and perplexity = e^1.04 ≈ **2.83**.

## From pretrained model to assistant

1. **Pretraining.** Next-token prediction on broad text and code. The model learns grammar, facts and patterns, and it continues text rather than following instructions.
2. **Supervised fine-tuning (instruction tuning).** Training on curated examples of instructions and good responses (Chapter 10 covers fine-tuning in depth).
3. **Preference tuning.** Training on human or AI judgments of which of two responses is better (RLHF, DPO and related methods), shaping helpfulness, tone and refusal behavior.

None of these steps gives the model access to *your* current refund policy. Facts learned in pretraining are frozen at the training cutoff and may be outdated, which is why Part IV retrieves evidence at request time.

## Generation: one token at a time

To generate, the model:

1. computes the next-token distribution for the current sequence;
2. chooses a token according to the **decoding strategy**;
3. appends it to the sequence and repeats, until it emits an end token, hits a stop sequence or reaches the output limit.

Each choice becomes input for the next step. An early wrong token, such as the wrong policy date, conditions everything after it, and the model rarely goes back to correct it.

## Decoding strategies

| Strategy | How | Character |
|---|---|---|
| Greedy | Always pick the most likely token | Deterministic, can be repetitive |
| Temperature sampling | Divide logits by T, softmax, sample | T < 1 is sharper, T > 1 is flatter |
| Top-k | Sample only among the k most likely tokens | Cuts off the long tail |
| Top-p (nucleus) | Sample among the smallest set whose probability sums to ≥ p | Adapts the candidate count to the model's confidence |
| Beam search | Keep the b best partial sequences | Used in translation, rarely in chat |

### Temperature in detail

Temperature divides the logits before the softmax: pᵢ ∝ exp(zᵢ / T). For two tokens, the odds between them are exp((z₁ − z₂) / T). Halving T doubles the logit gap, which **squares** the odds.

## Worked example

If two candidate tokens have odds 3 to 1, dividing their logits by temperature 0.5 squares those odds to 9 to 1. A sharper distribution can still favor an incorrect policy date.

Step by step, for the next token after “Refunds are accepted within”:

| Token | Logit | p at T = 1 | Logit / 0.5 | p at T = 0.5 | p at T = 2 |
|---|---|---|---|---|---|
| “14” | ln 3 ≈ 1.10 | 0.75 | 2.20 | 0.90 | ≈ 0.63 |
| “30” | 0 | 0.25 | 0 | 0.10 | ≈ 0.37 |

- At T = 1 the odds are 3:1. At T = 0.5 they become 9:1. At T = 2 they become √3:1 ≈ 1.73:1.
- Suppose the current policy says **30** days and the model learned “14” from an older policy in its training data. Lowering the temperature makes the model *more consistently wrong*. Temperature redistributes confidence among candidates the model already prefers. It does not add knowledge. The fix is to put the current policy text in the context (Chapter 8).

### Top-p example

Suppose the next-token probabilities are 0.5, 0.3, 0.15 and 0.05. With top-p = 0.9, keep tokens until the cumulative sum reaches 0.9: 0.5 + 0.3 + 0.15 = 0.95 ≥ 0.9, so the first three are kept and renormalized to about 0.53, 0.32 and 0.16. The 5% tail is never sampled.

## Choosing settings for a support assistant

- **Classification, extraction and structured output:** temperature 0 (or near it) for consistency.
- **Customer-facing drafts:** a low temperature (around 0.2–0.7) keeps tone natural without wandering.
- **Brainstorming:** a higher temperature for variety.
- Always set a **maximum output length** and **stop sequences**, and remember that temperature 0 is not always bit-for-bit deterministic on shared serving infrastructure.

## In Python

```python
import math
import random


def softmax(logits, temperature=1.0):
    scaled = [z / temperature for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def top_p_filter(probs, p):
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    kept, cumulative = [], 0.0
    for i in order:
        kept.append(i)
        cumulative += probs[i]
        if cumulative >= p:
            break
    total = sum(probs[i] for i in kept)
    return {i: probs[i] / total for i in kept}


logits = [math.log(3), 0.0]                 # tokens "14" and "30"
for t in (1.0, 0.5, 2.0):
    print(t, [round(x, 2) for x in softmax(logits, t)])

print({k: round(v, 2) for k, v in top_p_filter([0.5, 0.3, 0.15, 0.05], 0.9).items()})

rng = random.Random(0)
probs = softmax(logits, 0.5)
samples = [rng.choices(["14", "30"], weights=probs)[0] for _ in range(1000)]
print(samples.count("14") / 1000)          # about 0.9

loss = -(math.log(0.5) + math.log(0.25)) / 2
print(round(loss, 2), round(math.exp(loss), 2))  # 1.04 2.83
```

## Common pitfalls

- **Treating fluency as accuracy.** The objective rewards plausible continuations, not true ones.
- **Using temperature to fix factual errors.** It changes variability, not knowledge.
- **No length limit or stop sequence.** Generation runs to the window limit, wasting time and money.
- **Comparing models at different settings.** Evaluate candidate models with the same decoding configuration.
- **Assuming the model knows recent facts.** Its knowledge ends at its training cutoff, and it does not know your internal policies at all.

## Key takeaways

- Pretraining minimizes next-token cross-entropy. Perplexity is its exponential.
- Instruction and preference tuning turn a text continuer into an assistant, but they do not add your private or current facts.
- Generation appends one chosen token at a time, so early errors propagate.
- Temperature, top-k and top-p reshape the model's existing preferences. Grounding with evidence changes what it knows.

## Check your understanding

1. Why might a deterministic decoder repeat the same factual mistake?
2. Two tokens have odds 4:1 at T = 1. What are the odds at T = 0.5 and at T = 2?
3. With probabilities 0.6, 0.25, 0.1 and 0.05 and top-p = 0.8, which tokens remain and with what renormalized probabilities?
4. A model's perplexity on your support transcripts is much higher than on general web text. What does that suggest?

<details markdown="1">
<summary>Answers</summary>

1. Greedy or temperature-0 decoding always picks the most probable token. If the model's most probable continuation is wrong, for example an outdated policy, it produces that same wrong answer every time. Determinism makes errors consistent, not rarer.
2. At T = 0.5 the logit gap doubles, so the odds are 4² = **16:1**. At T = 2 it halves, so the odds are √4 = **2:1**.
3. 0.6 + 0.25 = 0.85 ≥ 0.8, so the first two remain: 0.6 / 0.85 ≈ **0.71** and 0.25 / 0.85 ≈ **0.29**.
4. Your text is unlike the model's training data, with product names, internal jargon and ticket formats. Expect weaker performance on it, provide more context in prompts, and consider adaptation (Chapter 10) if prompting and retrieval are not enough.

</details>

*Last reviewed: 2026-12-16*

**Next** → [7.4 Transformer blocks and mixture of experts](transformer-blocks-and-experts.md)
