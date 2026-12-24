[Back to chapter](README.md) | [Back to book](../../README.md)

# 11.1 Latency and batching

Track queue time, time to first token and completion time separately. Batching spreads computation across requests but can add waiting time.

An assistant that drafts the right reply in 40 seconds is less useful than one that drafts a good reply in 4. Latency shapes how agents use the tool, how much hardware you need, and what each ticket costs. This lesson breaks a request's time into parts, explains how language-model serving differs from classic model serving, and shows where batching, caching and shorter outputs pay off.

## Learning objectives

After this lesson you can:

- decompose end-to-end latency into queueing, prefill and decode time;
- estimate completion time from time to first token and token throughput;
- explain how batching trades latency for throughput, and what continuous batching changes;
- report latency with percentiles and choose the optimization that targets the bottleneck.

## Where the time goes

For one assistant request:

```
 arrive ─► queue ─► retrieval ─► prefill (read prompt) ─► first token ─► decode … ─► last token
          └wait┘   └── tens to hundreds of ms ──┘        └─ TTFT ─┘          └ tokens / rate ┘
```

| Component | Driven by | Typical lever |
|---|---|---|
| Queue time | Load relative to capacity | More replicas, autoscaling, priority queues |
| Retrieval | Index size, reranker | Smaller candidate pools, caching, faster rerankers |
| Prefill | Prompt length | Shorter prompts, prompt caching |
| Decode | Output length ÷ tokens per second | Shorter outputs, faster or smaller models (lesson 11.4) |

Two metrics matter most for generation:

- **Time to first token (TTFT)**: queue + retrieval + prefill. With **streaming**, this is when the user first sees something happen.
- **Time per output token** (or its inverse, tokens per second): how fast text appears after that.

End-to-end latency ≈ TTFT + (output tokens − 1) / tokens per second. For simplicity this book counts every token after the first.

## Worked example

At 40 output tokens per second, 200 additional tokens take five seconds after the first token. Cutting queue delay by 100 milliseconds helps responsiveness while shorter drafts can save seconds.

Step by step, for a draft with TTFT = 250 ms:

1. **Decode time** = 200 / 40 = **5 s**.
2. **Total** ≈ 0.25 + 5 = **5.25 s**.
3. **Option A: cut queue delay by 100 ms.** Total ≈ 5.15 s. The draft *starts* sooner, which matters for perceived responsiveness, but the total barely changes.
4. **Option B: shorten drafts to 120 tokens.** Decode = 3 s and total ≈ 3.25 s, two seconds saved. If agents trim the long drafts anyway, the shorter draft is also better.
5. **Option C: a model twice as fast (80 tokens/s).** Decode = 2.5 s and total ≈ 2.75 s, at the cost of a quality re-evaluation (Chapter 10).

The lesson: **find the dominant term first**. For long outputs, decode time dominates, and output length is the cheapest lever.

## Batching

A GPU running one request at a time is mostly idle, because decoding a single token for a single sequence does not use its arithmetic capacity. **Batching** processes several requests together, so one pass through the model's weights serves many sequences.

| Mode | How | Effect |
|---|---|---|
| No batching | One request at a time | Lowest per-request latency at very low load, poor throughput |
| Static batching | Wait for N requests (or a timeout), run them together to completion | Higher throughput, but requests wait to fill the batch and short ones wait for long ones |
| Continuous (in-flight) batching | Add and remove sequences at every decoding step | High throughput without waiting for the slowest sequence. Standard in modern LLM servers |

The trade-off: larger batches raise **throughput** (tokens per second across all users) and lower cost per token, but each sequence's own tokens may come slightly slower, and requests may wait to join. Set batch size and wait limits against a latency target, not to maximize throughput alone.

### The KV cache

During decoding, each new token attends to all previous tokens (lesson 7.2). Recomputing their keys and values every step would be wasteful, so servers keep them in a **key–value (KV) cache**. The cache grows with sequence length × batch size, and GPU memory for it often limits how many requests can be batched. Long prompts therefore cost twice: slower prefill and fewer concurrent requests.

**Prompt (prefix) caching** reuses the KV cache for a shared prompt prefix, such as the same system instructions on every request, cutting prefill time and cost for the repeated part. Put stable content first and variable content (ticket, passages) last to benefit from it.

## Measuring latency properly

- **Use percentiles, not averages.** Report p50 (typical), p95 and p99 (the slow tail that agents remember). A mean of 3 s can hide a p99 of 20 s.
- **Measure each component.** Log timestamps at arrival, retrieval start and end, first token and last token, so you can see *which* part slowed down.
- **Measure under realistic load.** Latency at 1 request per second says little about 50.
- **Track output length** alongside latency. A prompt change that makes drafts 50% longer makes them 50% slower to decode.

## In Python

```python
import statistics


def latency_ms(ttft_ms, extra_tokens, tokens_per_second):
    return ttft_ms + extra_tokens / tokens_per_second * 1000


print(latency_ms(250, 200, 40))   # 5250.0
print(latency_ms(150, 200, 40))   # 5150.0  (queue cut by 100 ms)
print(latency_ms(250, 120, 40))   # 3250.0  (shorter draft)


def percentiles(samples):
    qs = statistics.quantiles(samples, n=100)
    return {"p50": round(qs[49]), "p95": round(qs[94]), "p99": round(qs[98])}


observed = [1800, 2100, 2300, 2500, 2600, 2900, 3100, 3300, 4000, 19000] * 10
print(round(statistics.mean(observed)), percentiles(observed))
```

The mean (about 4,360 ms) describes no actual request. The median is about 2,750 ms, and the tail is far worse than either.

## Common pitfalls

- **Optimizing the wrong component**, such as shaving milliseconds off retrieval while outputs grow by hundreds of tokens.
- **Reporting averages only.**
- **Benchmarking without load or with short prompts** that do not resemble production.
- **Static batching with long timeouts**, which adds waiting to every request at low traffic.
- **Ignoring KV-cache memory** when increasing context length, which then reduces concurrency.

## Key takeaways

- Latency = queue + retrieval + prefill (together, TTFT) + decode. Measure each part.
- With streaming, TTFT drives perceived responsiveness, and output length drives total time.
- Batching raises throughput and lowers cost. Continuous batching avoids waiting on the slowest sequence.
- Report p50, p95 and p99 under realistic load, and track output length alongside latency.

## Check your understanding

1. Which metric would a user notice first with streamed output?
2. TTFT is 600 ms, the model generates 50 tokens/s, and drafts average 300 tokens. What is the expected completion time, and which change would cut it most: halving TTFT or capping drafts at 200 tokens?
3. Why can increasing the maximum context length reduce the number of requests a server can handle at once?
4. Your p50 latency is stable but p99 has doubled. Name two possible causes.

<details markdown="1">
<summary>Answers</summary>

1. **Time to first token**. It determines how long the user stares at nothing before text starts appearing.
2. 0.6 + 300/50 = 0.6 + 6 = **6.6 s**. Halving TTFT gives 6.3 s. Capping at 200 tokens gives 0.6 + 4 = **4.6 s**, the bigger improvement.
3. The KV cache for each request grows with its sequence length. With longer contexts, each request takes more GPU memory, so fewer fit in a batch.
4. A small share of requests with very long prompts or outputs, queueing during traffic bursts, a slow downstream tool or retrieval call for some tickets, retries after timeouts, or a noisy-neighbour effect on shared hardware.

</details>

*Last reviewed: 2026-12-16*

**Next** → [11.2 Versioning and rollouts](versioning-and-rollouts.md)
