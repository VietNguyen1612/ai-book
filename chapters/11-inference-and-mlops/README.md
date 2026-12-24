# Chapter 11 — Inference and MLOps

Operate the service under changing traffic and data.

## Why this chapter matters

Launch is the start of the work, not the end. Once the assistant handles real tickets, the questions change: Is it fast enough at peak load? Which of last week's five changes caused today's regression? Did quality fall, or did the traffic change? This chapter covers the operational practices that keep an AI system fast, reproducible and trustworthy as everything around it moves.

## What you will be able to do

- Break latency into queueing, prefill and decode, and choose the optimization that targets the bottleneck.
- Version every output-shaping component in a release manifest, roll out gradually, and isolate regressions with factorial replays.
- Monitor inputs, outputs and outcomes by segment, quantify drift, and separate mix effects from quality changes.
- Estimate what quantization, distillation and speculative decoding would save, and what each could break.

## Prerequisites

[Chapter 7](../07-transformers-and-language-models/README.md) on tokens, attention and decoding, [Chapter 8](../08-retrieval-augmented-generation/README.md) on indexes, [Chapter 9](../09-ai-applications-and-agents/README.md) on application design and [Chapter 10](../10-model-adaptation-and-evaluation/README.md) on evaluation datasets.

## Table of contents

### [11.1 Latency and batching](latency-and-batching.md)

Track queue time, time to first token and completion time separately. Batching spreads computation across requests but can add waiting time. Covers latency decomposition, streaming, static and continuous batching, the KV cache, prompt caching and percentiles.

### [11.2 Versioning and rollouts](versioning-and-rollouts.md)

Version the model, tokenizer, instructions, index and application together. Keep a reproducible configuration for each experiment. Covers release manifests, request replay, shadow, canary and A/B rollouts, rollback triggers and factorial replays.

### [11.3 Monitoring and drift](monitoring-and-drift.md)

Monitor input mix and outcomes by segment. A change in inputs is a reason to investigate. Delayed labels help determine whether quality changed. Covers monitoring layers, kinds of drift, PSI, mix-adjusted metrics, delayed labels and actionable alerts.

### [11.4 Quantization, distillation and speculative decoding](smaller-and-faster-models.md)

Quantization stores numbers with fewer bits, distillation trains a small model to imitate a large one, and speculative decoding lets a small model guess ahead. Covers memory arithmetic for weights and the KV cache, rounding error, teacher and student accuracy, and acceptance rates.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| TTFT | Time to first token: queue + retrieval + prefill |
| Decode rate | Output tokens generated per second |
| Continuous batching | Adding and removing sequences at each decoding step |
| KV cache | Stored keys and values of earlier tokens, reused while decoding |
| p95 / p99 | Latency that 95% / 99% of requests stay under |
| Release manifest | Immutable record pinning every output-shaping component |
| Canary | Small share of traffic served by a new version |
| Rollback trigger | Predefined metric threshold that reverts a release |
| Covariate / prior / concept drift | Shift in inputs / in label mix / in the correct answer itself |
| PSI | Population stability index, a measure of distribution shift |
| Mix-adjusted metric | Segment scores reweighted to a fixed reference mix |
| Quantization | Storing weights or cache values with fewer bits plus a scale |
| Distillation | Training a small student model to reproduce a larger teacher |
| Speculative decoding | A draft model proposes tokens that the target model checks in one pass |
| Acceptance rate | Share of drafted tokens that the target model keeps |

## An on-call runbook outline

When a quality or latency alert fires:

1. Check for releases in the last 24 hours: compare release IDs on affected requests.
2. Check system health: error rates, timeouts and the latency breakdown by component.
3. Check the input mix: segment shares and PSI against the reference.
4. Check per-segment and mix-adjusted quality.
5. Check index freshness: recently changed documents and re-indexing status.
6. If a release is implicated and a rollback trigger is met, roll back first and investigate after.

## Homework

[Practice latency ms](homework/questions.md)

[Back to book](../../README.md)
