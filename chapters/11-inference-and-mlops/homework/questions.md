[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 11 lab — Inference and MLOps

This lab has a short Python exercise, an operations problem set and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `latency_ms(first_ms, extra_tokens, tokens_per_second)` in [hw_latency_ms.py](hw_latency_ms.py). Estimate total milliseconds given a positive generation rate.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/11-inference-and-mlops/homework/hw_latency_ms.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- Converts seconds of decode time to milliseconds: `extra_tokens / tokens_per_second × 1000`.
- Zero extra tokens returns `first_ms` unchanged.
- Returns a number that compares equal to the expected integer in the tests (`5250.0 == 5250` is `True` in Python).

### Hints

<details markdown="1">
<summary>Hint</summary>

Add the time to first token to the decode time. Watch the units: the rate is per second and the result is in milliseconds.

</details>

### Stretch goals

1. Raise `ValueError` for a non-positive `tokens_per_second`.
2. Write `p95(samples)` using `statistics.quantiles` and test it on a list with one very slow request.
3. Write `mix_adjusted(reference_shares, segment_scores)` and reproduce the 0.88 from [lesson 11.3](../monitoring-and-drift.md).

## Operations problems

1. TTFT is 400 ms and the model decodes 60 tokens/s. Drafts average 240 tokens. What is the expected latency? A new prompt makes drafts 30% longer. What is the new latency?
2. You release a new reranker and a new prompt together, and agent rejection rate rises from 12% to 17%. Describe the experiment that tells you which change (or which combination) is responsible.
3. Segment scores are billing 0.92, technical 0.80 and account 0.85. The reference mix is 50/30/20 and this week's mix is 30/50/20. Compute the raw combined score for both mixes, and state whether quality changed.
4. Product-category shares move from (0.6, 0.3, 0.1) to (0.5, 0.3, 0.2). Compute the PSI.
5. A 13-billion-parameter model must run on a GPU with 24 GB of memory. How much do the weights need at 16 and at 4 bits? If each request's KV cache takes 0.5 GB, how many concurrent requests fit at 4 bits, at most?
6. Speculative decoding drafts 3 tokens at an acceptance rate of 0.7, and each draft step costs 0.15 of a target pass. What is the expected speedup?

<details markdown="1">
<summary>Answers</summary>

1. 0.4 + 240/60 = **4.4 s**. With 312 tokens: 0.4 + 5.2 = **5.6 s**.
2. Replay the frozen regression set (and a sample of recent tickets) under all four combinations: old/new reranker × old/new prompt, scored with the same rubric or judge. Compare the main effects and the interaction (lesson 11.2). Meanwhile, if the rollback trigger is met, roll back to the previous manifest.
3. Reference: 0.5 × 0.92 + 0.3 × 0.80 + 0.2 × 0.85 = 0.46 + 0.24 + 0.17 = **0.87**. This week: 0.276 + 0.40 + 0.17 = **0.846**. Segment scores are unchanged, so this is a mix effect, not a quality change.
4. (0.5 − 0.6) ln(0.5/0.6) + 0 + (0.2 − 0.1) ln(2) ≈ 0.0182 + 0.0693 ≈ **0.088**, a small shift.
5. **26 GB** at 16 bits, which does not fit, and **6.5 GB** at 4 bits. The remaining 17.5 GB holds at most 17.5 / 0.5 = **35** requests, and fewer in practice because of other overhead. Re-evaluate quality by slice before using the 4-bit version.
6. Tokens per round: (1 − 0.7⁴) / 0.3 ≈ 2.53. Cost per round: 1 + 3 × 0.15 = 1.45. Speedup ≈ **1.75×**, if the hardware has spare capacity.

</details>

## Design exercise

Operate the service under changing traffic and data. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Latency budget.** Targets for TTFT and p95 completion, and the biggest lever you would pull if they are missed.
2. **Release process.** What goes in the manifest, the rollout stages, rollback triggers and who owns rollback.
3. **Dashboards.** Two metrics per monitoring layer (health, inputs, outputs, outcomes), with segments.
4. **A concrete ticket** that you could replay from logs, and what those logs must contain.
5. **Failure case.** For example, a policy change that silently invalidates answers while every dashboard stays green. How would you detect it?

**Next** → [12.1 Privacy and data boundaries](../../12-responsible-ai-and-system-design/privacy-and-data-boundaries.md)
