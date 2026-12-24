[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 9 lab — AI Applications and Agents

This lab has a short Python exercise, a validation-and-retry problem set and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `can_call(used, limit, remaining, cost)` in [hw_can_call.py](hw_can_call.py). Allow a call only below the call limit and within the remaining budget.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/09-ai-applications-and-agents/homework/hw_can_call.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- `used` must be strictly below `limit`. With `used == limit` the call is refused.
- `cost` must fit in `remaining`. A cost exactly equal to the remaining budget is allowed.
- Both conditions must hold.

### Hints

<details markdown="1">
<summary>Hint</summary>

Combine `used < limit` and `cost <= remaining` with `and`, and return the boolean directly.

</details>

### Stretch goals

1. Add a time budget: `can_call(used, limit, remaining, cost, elapsed=0, max_seconds=60)`.
2. Write `run_until_budget(costs, limit, budget)` that walks through a list of call costs and returns how many calls were made before `can_call` refused.
3. Floating-point costs such as 0.1 + 0.2 do not add up exactly. How would you keep the budget check exact? (Consider integer cents or `decimal.Decimal`.)

## Validation and retry problems

1. A router may return queues `billing`, `technical`, `account` or `needs_triage`, and evidence IDs from the request. For each response, say whether it passes and why. The provided IDs are `{kb#1, kb#4}`.
   - a. `{"queue": "billing", "evidence_ids": ["kb#4"]}`
   - b. `{"queue": "Billing", "evidence_ids": ["kb#1"]}`
   - c. `{"queue": "technical", "evidence_ids": ["kb#2"]}`
   - d. `{"queue": "needs_triage", "evidence_ids": []}`
2. A side-effecting call times out three times. The client generated a new UUID for each attempt. In the worst case, how many times did the action happen?
3. An agent's budget is 8 model calls and $0.10. Calls cost $0.015 each. Which budget binds first?
4. Classify each failure as retryable or permanent: HTTP 503, HTTP 404 for the order, a schema validation error in the model's output, a rate-limit response.
5. An agent has a 1,500-token fixed prompt and adds 1,000 tokens per step. How many input tokens do eight steps read? What if the history is compacted to 400 tokens after step 4?
6. An agent can call `search_public_web`, `get_customer_history` and `post_to_public_forum`. Which dangerous combination does it have (lesson 9.5)? Name two different ways to remove it.

<details markdown="1">
<summary>Answers</summary>

1. a passes. b fails, because enums are case-sensitive (normalize deliberately if you want to accept it). c fails, because `kb#2` was not provided (an invented reference). d passes, as an explicit abstention.
2. Up to **3** times, plus once more if a fourth attempt succeeded. Each attempt looked like a new operation to the server.
3. $0.10 / $0.015 = 6.67, so the spend budget allows only **6** calls before the 8-call limit is reached. Spend binds first.
4. 503: retryable with backoff. 404: permanent. Schema error: retry the *model* once with corrective feedback (lesson 9.1), then fall back. Rate limit: retryable after the indicated delay.
5. Without compaction: 8 × 1,500 + 1,000 × (8 × 7 / 2) = 12,000 + 28,000 = **40,000**. With it: the first four steps read 4 × 1,500 + 6,000 = 12,000, and the last four read 4 × 1,900 + 6,000 = 13,600, for **25,600** in total.
6. Untrusted content (web pages), private data (customer history) and an outward channel (the forum). For example, drop the forum tool or require a person to approve each post, or split the work so that the agent that reads the web has no access to customer history.

</details>

## Design exercise

Turn an answer generator into a bounded support workflow. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Shape.** Which steps are a fixed workflow and which, if any, need a loop.
2. **Tools.** Two or three narrow tools with one-sentence descriptions, marked read-only or side-effecting.
3. **Guards.** Output validation, authorization checks and idempotency keys for side effects.
4. **Budgets and outcomes.** Limits on calls, time and spend, and the list of terminal outcomes with their hand-offs.
5. **A concrete ticket** traced end to end, and a **failure case**, such as a customer message containing instructions aimed at the model, a tool that returns stale data, or a loop that keeps searching.

**Next** → [10.1 Error analysis and datasets](../../10-model-adaptation-and-evaluation/error-analysis-and-datasets.md)
