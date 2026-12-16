[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 7 lab — Transformers and Language Models

This lab has a short Python exercise, an attention-and-decoding problem set and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `remaining(window, prompt, reserve)` in [hw_remaining.py](hw_remaining.py). Compute the nonnegative token budget left for evidence.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/07-transformers-and-language-models/homework/hw_remaining.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- The normal case: `window − prompt − reserve`.
- Overflow: when the prompt plus reserve exceed the window, return `0`, never a negative budget.
- Zero prompt and zero reserve leave the full window.

### Hints

<details markdown="1">
<summary>Hint</summary>

`max(0, ...)` clamps a negative result to zero.

</details>

### Stretch goals

1. Write `fit_passages(budget, passage_tokens, overhead=30)` that takes passages in ranked order and returns how many fit, never skipping a passage to squeeze in a later, smaller one. Why might skipping be tempting, and why is it risky?
2. Write `trim_history(turns, budget)` that keeps the first turn (the original request) and as many of the most recent turns as fit. Each turn is a `(role, tokens)` pair.
3. When `remaining` returns 0, what should the application do instead of calling the model? Write down a policy.

## Attention and decoding problems

1. Scaled scores for three visible tokens are ln 1, ln 2 and ln 5. Compute the attention weights.
2. With values 10, 20 and 0 for those tokens, what is the output?
3. Two tokens have probabilities 0.8 and 0.2 at T = 1. What are their probabilities at T = 0.5?
4. A model assigns probability 0.1 to each of the four tokens of a correct continuation. What are its loss and perplexity on that continuation?

<details markdown="1">
<summary>Answers</summary>

1. The exponentials are 1, 2 and 5, summing to 8. The weights are **0.125, 0.25 and 0.625**.
2. 1.25 + 5 + 0 = **6.25**.
3. The odds are 4:1, and squaring them gives 16:1, so the probabilities are **16/17 ≈ 0.94** and **1/17 ≈ 0.06**.
4. The loss is −ln 0.1 ≈ **2.30** per token and the perplexity is e^2.30 = **10**. The model is as uncertain as choosing among 10 equally likely tokens.

</details>

## Design exercise

Explain how a model generates a response one token at a time. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Prompt layout.** The parts of the prompt for a reply to a concrete ticket, with a token budget for each.
2. **Generation.** How the first few tokens of the reply are produced, step by step, including how each depends on earlier ones.
3. **Settings.** The temperature, output limit and stop sequences you would choose, and why.
4. **Failure case.** A ticket where the model produces a fluent but wrong answer, for example an outdated return window, and why decoding settings alone cannot fix it.
5. **Mitigation.** What you would add to the prompt or the system to make the right answer available.

**Next** → [8.1 Chunking and indexing](../../08-retrieval-augmented-generation/chunking-and-indexing.md)
