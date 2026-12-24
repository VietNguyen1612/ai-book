[Back to chapter](README.md) | [Back to book](../../README.md)

# 11.4 Quantization, distillation and speculative decoding

Quantization stores a model's numbers with fewer bits. Distillation trains a small model to imitate a large one. Speculative decoding lets a small model guess ahead while the large one checks. Each fixes a different bottleneck.

[Lesson 11.1](latency-and-batching.md) showed that long replies spend most of their time in decoding, and that memory limits how many requests can be batched. This lesson covers three ways to attack those limits when you host a model yourself. If you use a hosted API, your provider makes these choices for you, but knowing them helps you read a price list, understand why a “fast” variant behaves differently, and decide whether a small model of your own is worth training.

## Learning objectives

After this lesson you can:

- choose a technique from the bottleneck you measured;
- calculate the memory needed for weights and for the KV cache at a given precision;
- quantize a few numbers by hand and explain why outliers hurt;
- explain how distillation differs from ordinary fine-tuning, and what a student inherits;
- compute the expected gain from speculative decoding and say when it slows things down.

## Start from the bottleneck

| Problem | First candidate | What changes in the output |
|---|---|---|
| Model does not fit in memory, or too few requests fit in a batch | Quantization | Slightly different, so re-evaluate |
| Cost per request is too high for a narrow, high-volume task | Distillation | A different model, so evaluate fully |
| Decoding is slow for each user, and hardware has spare capacity | Speculative decoding | Same distribution in the standard form |
| Prompt processing is slow | Shorter prompts, prompt caching (11.1) | None from caching |
| Replies are too long | Ask for shorter ones | Often an improvement |

The last two are cheaper than anything else on this page, so try them first.

## Quantization

Model weights are often stored as 16-bit numbers. **Quantization** maps them to a small set of levels, such as 8-bit or 4-bit integers, plus a scale factor to convert back.

```
memory for weights = parameters × bits / 8
```

| Precision | Weights of an 8-billion-parameter model |
|---|---|
| 16-bit | 16 GB |
| 8-bit | 8 GB |
| 4-bit | 4 GB, plus a little for the scales |

Smaller weights can also be *faster*. To produce one token for one sequence, a dense model reads all its weights from memory. At 200 GB per second, a 16 GB model cannot exceed 200 / 16 = 12.5 tokens per second, while a 4 GB version could reach 50. That is an upper limit, and real speeds are lower.

### How the rounding works

The simplest scheme is symmetric. For b bits, use integers from −(2ᵇ⁻¹ − 1) to 2ᵇ⁻¹ − 1, so −7 to 7 for 4 bits:

```
scale = max|w| / (2ᵇ⁻¹ − 1)
stored integer = round(w / scale)
recovered weight = stored integer × scale
```

One large weight stretches the scale and wipes out the detail in all the small ones. Practical methods therefore keep **a separate scale for each channel or small group** of weights, and many choose the rounding using a small **calibration set** of typical inputs.

### What to expect

- Well-tuned 8-bit quantization usually costs little quality. 4-bit is riskier, and small models tend to suffer more than large ones.
- The loss is uneven. Average scores can hold while rare languages, long inputs or exact calculations get worse, so check your slices (lesson 10.1).
- Quantizing after training is the common route. **Quantization-aware training**, which simulates the rounding during training, costs more and can recover quality at low precision.
- Published rankings of methods disagree across models and tasks. Compare on your own evaluation set.

### The KV cache takes memory too

The KV cache from lesson 11.1 stores a key and a value for each token in each layer:

```
bytes per sequence = 2 × layers × KV heads × head size × tokens × bytes per number
```

With 32 layers, 8 KV heads of size 128, 8,000 tokens and 2 bytes per number, that is 2 × 32 × 8 × 128 × 8,000 × 2 ≈ **1.05 GB per request**. Twenty concurrent requests need 21 GB, more than the weights. Quantizing the weights does not shrink this. Shorter prompts do, and so does storing the cache at lower precision.

## Distillation

**Distillation** trains a small **student** model to reproduce the behavior of a large **teacher**. There are two main forms:

- **Learning from outputs.** The teacher writes answers for many inputs, and the student is fine-tuned on them (lesson 10.2). It needs only the teacher's text.
- **Learning from probabilities.** The student is trained to match the teacher's whole distribution over classes or tokens. These **soft targets** carry more information than a single label. For one ticket, “billing 0.70, account 0.28, shipping 0.02” also teaches that billing and account are easily confused. A temperature above 1 (lesson 7.3) is often used during training to make the small probabilities visible.

Distillation works best for a **narrow, high-volume task**, such as routing. It is a poor way to get a small model that does everything.

What to watch for:

- **The student inherits mistakes.** It learns the teacher's errors and biases as faithfully as its good answers. Filter teacher outputs with your validators, and have people review a sample.
- **Agreement is not accuracy.** If the teacher is 92% accurate and the student agrees with it on 95% of tickets, the student's accuracy could be anywhere from 87% to 97%. Measure it on human labels.
- **Permission.** Many model licenses and API terms restrict using outputs to train other models. Check before collecting data.
- **Personal data.** Training examples built from tickets need the treatment in lesson 12.1.

## Speculative decoding

Decoding is slow because each token waits for the one before it, while checking several tokens at once costs a large model about as much time as producing one. **Speculative decoding** uses that gap:

1. A small, fast **draft model** proposes the next γ tokens.
2. The large **target model** scores all of them in one pass.
3. Going left to right, each draft token x is accepted with probability min(1, p(x) / q(x)), where p is the target's probability and q is the draft's.
4. At the first rejection, a replacement is sampled from the leftover distribution, proportional to max(0, p − q), and the rest of the draft is thrown away. If every token is accepted, the target adds one more.

Steps 3 and 4 are built so that the output follows **exactly the target model's distribution**. The draft model affects speed, not quality. Variants that relax the acceptance rule give up that guarantee.

If each token is accepted with probability α, independently, one round produces on average

```
expected tokens per round = (1 − α^(γ+1)) / (1 − α)
```

The gain depends on how well the draft predicts the target. Predictable text, such as templated replies or code, is accepted often. It helps a single user's speed most. On a busy server where batching already fills the hardware, the wasted drafts compete with real work, and the gain can shrink or vanish. Time to first token does not improve, because the prompt must still be processed.

## Worked example

With an acceptance rate of 0.8 and four drafted tokens, one round yields 3.36 tokens. If each draft token costs a tenth of a target pass, decoding is 2.4 times as fast. At an acceptance rate of 0.2 it is slower than not drafting.

**Speculative decoding.** One round costs one target pass plus γ draft steps: 1 + 4 × 0.1 = 1.4. Normal decoding produces one token per pass.

| Acceptance α | Tokens per round | Cost per round | Speedup |
|---|---|---|---|
| 0.8 | (1 − 0.8⁵) / 0.2 = 3.36 | 1.4 | **2.40×** |
| 0.5 | (1 − 0.5⁵) / 0.5 = 1.94 | 1.4 | 1.38× |
| 0.2 | (1 − 0.2⁵) / 0.8 = 1.25 | 1.4 | **0.89×** |

**Quantization.** Store the weights 0.70, −0.32, 0.06 and 0.21 in 4 bits.

1. The scale is 0.70 / 7 = 0.1.
2. The integers are 7, −3, 1 and 2, which recover 0.7, −0.3, 0.1 and 0.2. The largest error is 0.04.
3. Now add an outlier of 7.0 to the same group. The scale becomes 1.0 and the four weights become 1, 0, 0 and 0. Most of the information is gone, which is why groups are kept small.

**Exactness.** Let the target be p = (0.6, 0.3, 0.1) and the draft q = (0.5, 0.1, 0.4).

1. The chance of proposing and accepting each token is min(p, q) = (0.5, 0.1, 0.1), 0.7 in total.
2. The other 0.3 is resampled from max(0, p − q) = (0.1, 0.2, 0), normalized to (1/3, 2/3, 0), which adds (0.1, 0.2, 0).
3. The sum is (0.6, 0.3, 0.1), exactly p, although the draft was poor.

## In Python

```python
def weight_gb(params, bits):
    return params * bits / 8 / 1e9


print([weight_gb(8e9, b) for b in (16, 8, 4)])  # [16.0, 8.0, 4.0]


def kv_cache_gb(layers, kv_heads, head_size, tokens, bytes_per_number=2):
    return 2 * layers * kv_heads * head_size * tokens * bytes_per_number / 1e9


print(round(kv_cache_gb(32, 8, 128, 8000), 2))  # 1.05


def quantize(weights, bits):
    levels = 2 ** (bits - 1) - 1
    scale = max(abs(w) for w in weights) / levels
    codes = [round(w / scale) for w in weights]
    return codes, [round(c * scale, 2) for c in codes]


group = [0.70, -0.32, 0.06, 0.21]
print(quantize(group, 4))          # ([7, -3, 1, 2], [0.7, -0.3, 0.1, 0.2])
print(quantize(group + [7.0], 4))  # ([1, 0, 0, 0, 7], [1.0, 0.0, 0.0, 0.0, 7.0])


def speedup(alpha, gamma, draft_cost):
    tokens = (1 - alpha ** (gamma + 1)) / (1 - alpha)
    return tokens / (1 + gamma * draft_cost)


print([round(speedup(a, 4, 0.1), 2) for a in (0.8, 0.5, 0.2)])  # [2.4, 1.38, 0.89]


def speculative_distribution(p, q):
    """Exact output distribution for one drafted token."""
    accepted = [min(a, b) for a, b in zip(p, q)]
    leftover = [max(0.0, a - b) for a, b in zip(p, q)]
    rejected, total = 1 - sum(accepted), sum(leftover)
    return [a + (rejected * r / total if total else 0.0) for a, r in zip(accepted, leftover)]


result = speculative_distribution([0.6, 0.3, 0.1], [0.5, 0.1, 0.4])
print([round(x, 3) for x in result])  # [0.6, 0.3, 0.1]
```

## Common pitfalls

- **Optimizing before measuring.** If queue time dominates, none of these techniques is the first fix.
- **Checking only the average score** after quantizing, and missing a slice that broke.
- **Forgetting the KV cache** when planning memory.
- **Reporting a student's agreement with its teacher as accuracy.**
- **Testing speculative decoding with one user** and expecting the same gain under full load.
- **Swapping a quantized or distilled model in silently.** It is a new model version and belongs in the release manifest (lesson 11.2).

## Key takeaways

- Match the technique to the bottleneck: memory, cost per request or decoding speed.
- Weight memory is parameters × bits / 8, and long prompts can make the KV cache larger than the weights.
- Quantization errors grow with the scale of the group, so methods use many small groups. Re-evaluate by slice.
- Distillation suits narrow, high-volume tasks, and the student copies the teacher's mistakes.
- Standard speculative decoding keeps the target model's distribution, and its speedup depends on the acceptance rate and on spare capacity.

## Check your understanding

1. How much memory do the weights of a 70-billion-parameter model need at 16, 8 and 4 bits?
2. With γ = 3, α = 0.9 and a draft cost of 0.1, what are the tokens per round and the speedup?
3. After 4-bit quantization, overall routing accuracy falls from 91% to 90.5%, and accuracy on Portuguese tickets from 88% to 74%. Do you ship it?
4. A teacher is 90% accurate, and the student agrees with it on 96% of tickets. What range could the student's accuracy fall in?
5. Someone proposes speculative decoding to reduce time to first token. What do you say?

<details markdown="1">
<summary>Answers</summary>

1. **140 GB, 70 GB and 35 GB**, before the KV cache and other overhead.
2. (1 − 0.9⁴) / 0.1 = 3.439 tokens per round. The cost is 1.3, so the speedup is about **2.65×**.
3. Not for Portuguese tickets. The average hides a 14-point drop on one slice. Try 8-bit or a different method, or keep the original model for that slice, and evaluate again.
4. Between 90 − 4 = **86%** and 90 + 4 = **94%**. Only human labels can tell you where.
5. It does not help, because the prompt must be processed before any token can be drafted. Shorten the prompt, use prompt caching or reduce queue time instead.

</details>

*Last reviewed: 2026-12-24*

**Next** → [Chapter 11 lab](homework/questions.md)
