[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 10 lab — Model Adaptation and Evaluation

This lab has a short Python exercise, an analysis problem set and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `adapter_size(inputs, outputs, rank)` in [hw_adapter_size.py](hw_adapter_size.py). Count trainable values in two low-rank factors without biases.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/10-model-adaptation-and-evaluation/homework/hw_adapter_size.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- One factor maps inputs to rank (`inputs × rank`), and the other maps rank to outputs (`rank × outputs`).
- Non-square matrices: `adapter_size(3, 5, 2)` is `3 × 2 + 2 × 5 = 16`.
- Rank 1 gives `inputs + outputs`.

### Hints

<details markdown="1">
<summary>Hint</summary>

The total is `rank × (inputs + outputs)`.

</details>

### Stretch goals

1. Write `savings(inputs, outputs, rank)` returning the adapter size as a fraction of `inputs × outputs`.
2. Find the smallest rank at which the adapter is *no smaller* than the full matrix, for a 4,096 × 1,024 matrix.
3. Estimate adapter file size in megabytes for 96 matrices of 1,024 × 1,024 at rank 8, stored as 16-bit values.

## Analysis problems

1. A sample of 60 failed drafts breaks down as follows: input parsing 3, missing documentation 9, retrieval 21, reasoning 15, format 8, tone 4. What is the maximum share of failures that improving retrieval could fix? Which two categories would you investigate first, and why?
2. An oracle replay of the 21 retrieval failures with correct passages fixes 14. What does that tell you about the other 7?
3. Two reviewers label 40 drafts pass/fail. Each labels 36 as pass, and they agree on 34 of 40. Compute raw agreement and Cohen's kappa.
4. A model judge agrees with human reviewers 92% of the time overall but only 60% on multilingual tickets. Where can you use it?

<details markdown="1">
<summary>Answers</summary>

1. 21 / 60 = **35%**. Investigate retrieval (the largest category) and reasoning (the second largest, and the natural fine-tuning candidate). Format (8) is worth fixing in parallel because it is cheap. Missing documentation goes to the policy team.
2. Even with perfect evidence, those 7 still fail, so they also have a reasoning (or later-stage) problem. Fixing retrieval alone will leave them broken.
3. Raw agreement = 34 / 40 = **0.85**. Each reviewer passes 90%, so p_e = 0.9² + 0.1² = 0.82. κ = (0.85 − 0.82) / 0.18 ≈ **0.17**, weak agreement once chance is accounted for.
4. On the slices where it matches humans about as well as humans match each other, presumably the non-multilingual tickets. Keep human review for multilingual tickets, and re-validate after any change to the judge.

</details>

## Design exercise

Choose between improving retrieval, changing instructions and training a model. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Evidence.** The failure breakdown that motivates your choice (use the numbers above or your own).
2. **Choice.** Which lever you pull first and why, including cost and time to ship.
3. **Evaluation.** The datasets, deterministic checks, rubric criteria and any judge you will use to decide whether the change helped.
4. **A concrete ticket** that fails today and how your change would fix it.
5. **Failure case.** For example, fine-tuning improves style but reduces abstention, or a prompt fix helps English tickets and hurts French ones. How would your evaluation catch it?

**Next** → [11.1 Latency and batching](../../11-inference-and-mlops/latency-and-batching.md)
