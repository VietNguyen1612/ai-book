[Back to chapter](README.md) | [Back to book](../../README.md)

# 11.2 Versioning and rollouts

Version the model, tokenizer, instructions, index and application together. Keep a reproducible configuration for each experiment.

An AI system's behavior depends on far more than its model weights. The prompt template, the retrieval index, the embedding model that built it, the decoding settings and the validation code all shape every reply. If any of them can change without a record, you cannot explain yesterday's bad draft, compare two experiments fairly, or roll back with confidence. This lesson covers what to version, how to release changes gradually, and how to untangle a regression when several components changed at once.

## Learning objectives

After this lesson you can:

- list every component that determines an assistant's output and pin each one;
- write a release manifest that makes a configuration reproducible;
- choose between shadow, canary and A/B rollouts and define rollback triggers;
- isolate which change caused a regression with a factorial replay.

## What to version

| Component | Example identifier | Why it matters |
|---|---|---|
| Model | `provider-model-2026-10-01` or weights hash | Different models, and even dated snapshots, behave differently |
| Tokenizer | Bundled with the model | Changes token counts and budgets (7.1) |
| Prompt templates | `router-prompt@v14` | A one-word change can shift many outputs (9.1) |
| Decoding settings | temperature, max tokens, stop sequences | Change style and length (7.3) |
| Embedding model | `embedder@v3` | Index vectors must match the query embedder (6.1) |
| Index snapshot | `policy-index@2026-12-01` + document revisions | Determines what evidence exists (8.1) |
| Retrieval config | Pool size, k, RRF constant, reranker version | Determines what evidence is shown (8.2) |
| Application code | Git commit | Validation, tools, budgets, fallbacks (Chapter 9) |
| Evaluation sets | `regression@v7` | Scores are only comparable on the same set (10.1) |

Pin model versions explicitly. An alias such as “latest” can change underneath you when a provider updates it.

## The release manifest

Bundle all of these into one immutable, versioned **manifest** that the service loads at start-up:

```
release: assistant-2026-12-10
model: provider-model-2026-10-01
decoding: {temperature: 0.3, max_tokens: 400, stop: ["</reply>"]}
prompts: {router: v14, drafter: v22}
embedder: embedder@v3
index: policy-index@2026-12-01   # built with embedder@v3 from docs manifest d-0412
retrieval: {pool: 40, k: 5, rrf_k: 60, reranker: rerank@v2}
code: 9f42eeb
eval: {regression: v7, score: 0.91, date: 2026-12-09}
```

Every logged request records the release ID. Every experiment produces a manifest. Comparing two experiments is then a diff of two files rather than a reconstruction from memory.

## Reproducing a single request

To explain one bad draft, log enough to replay it exactly:

- request ID, timestamp and release ID;
- the input ticket (or a reference to it, subject to privacy rules, see Chapter 12);
- retrieved chunk IDs with their revisions and scores, in order;
- the fully rendered prompt (or its hash plus the inputs needed to rebuild it);
- the raw model output, the validation results and the final output;
- tool calls with their idempotency keys and results (lesson 9.2).

With these, you can replay the request against the same release, or against a new one to test a fix.

## Rollout strategies

| Strategy | How | Good for |
|---|---|---|
| Offline evaluation | Regression and slice sets (Chapter 10) | Every change, before anything else |
| Shadow | New version runs on live traffic, but its outputs are logged, not shown | Catching crashes, latency and format problems on real inputs with zero user impact |
| Canary | A small share of traffic (1–5%) gets the new version | Catching problems that need real users, with limited blast radius |
| A/B test | Traffic split for a fixed period, compared on outcome metrics | Measuring real effects such as agent edit rate or resolution time |
| Feature flag | Turn the new behavior on or off without a deploy | Fast rollback, per-segment enablement |

**Define rollback triggers in advance**, for example validation-failure rate above 2%, p95 latency above 8 s, or agent rejection rate up 5 points relative to control. Name an owner who can roll back without a meeting. Rollback should be a configuration change to the previous manifest, not a rebuild.

Assign canary and A/B traffic by **ticket or customer**, not by request, so a single conversation does not flip between versions mid-thread.

## Worked example

A new index ships with a new model and citation quality drops. Replay the same cases across the four old and new combinations. This reveals whether performance falls only when both changes are active.

Run the regression set four times:

| | Old index | New index |
|---|---|---|
| **Old model** | 0.90 (current) | 0.89 |
| **New model** | 0.91 | **0.78** |

Reading the table:

- Changing only the index: −0.01, within noise.
- Changing only the model: +0.01, a slight gain.
- Changing both: −0.12, far worse than the sum of the individual effects.

This is an **interaction**. Perhaps the new index uses longer chunks, and the new model cites the first passage regardless of which one supports the claim. Neither change is bad alone, but together they are. Shipping them in one release would have made the cause invisible. Diagnosing it took four runs of the same frozen cases, which is cheap compared with debugging production.

The general lesson: **change one component per release when you can**, and when you cannot, run the factorial replay before rollout.

## In Python

```python
import hashlib
import json
from itertools import product

manifest = {
    "model": "provider-model-2026-10-01",
    "decoding": {"temperature": 0.3, "max_tokens": 400},
    "prompts": {"drafter": "v22"},
    "index": "policy-index@2026-12-01",
    "embedder": "embedder@v3",
    "code": "9f42eeb",
}
release_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
print("release", release_id)


def factorial_replay(evaluate, models, indexes):
    return {(m, i): evaluate(m, i) for m, i in product(models, indexes)}


scores = {("old", "old"): 0.90, ("old", "new"): 0.89,
          ("new", "old"): 0.91, ("new", "new"): 0.78}
grid = factorial_replay(lambda m, i: scores[(m, i)], ["old", "new"], ["old", "new"])
interaction = (grid[("new", "new")] - grid[("new", "old")]
               - grid[("old", "new")] + grid[("old", "old")])
print(round(interaction, 2))  # -0.12: the combination is worse than its parts suggest
```

Hashing the manifest (with sorted keys) gives a short release ID that changes whenever any component changes.

## Common pitfalls

- **Floating versions** (“latest” model aliases, unpinned dependencies).
- **Index and embedder out of sync**: a new embedder for queries against an index built with the old one.
- **Bundling many changes into one release**, which hides interactions and makes rollback all-or-nothing.
- **No rollback trigger or owner**, so problems are debated instead of reverted.
- **Logging too little** to replay a request, or too much personal data (Chapter 12).

## Key takeaways

- Version every component that shapes outputs, and pin them in a single release manifest.
- Log the release ID and the retrieval and prompt details needed to replay any request.
- Roll out through offline evaluation, shadow, canary and A/B stages, with predefined rollback triggers and an owner.
- When components change together, a factorial replay on frozen cases reveals interactions.

## Check your understanding

1. What would you record to reproduce a single bad draft?
2. Why should canary assignment be per customer or ticket rather than per request?
3. A provider updates the model behind an alias and your validation-failure rate triples overnight. Which practice would have prevented the surprise?
4. In the factorial table, what would the new-model/new-index score have been if the two effects simply added up?

<details markdown="1">
<summary>Answers</summary>

1. The release ID (which pins model, prompts, decoding, index, embedder, retrieval config and code), the input ticket reference, the retrieved chunk IDs with revisions, scores and order, the rendered prompt or its hash and inputs, the raw output, validation results, tool calls with keys and results, and timestamps.
2. Otherwise one conversation could see different versions on different turns, with inconsistent answers, confusing context, and outcome metrics that cannot be attributed to either version.
3. Pinning a dated model version in the manifest and upgrading deliberately through the rollout process, with shadow traffic to catch format changes before users see them.
4. 0.90 − 0.01 + 0.01 = **0.90**. The observed 0.78 is 0.12 lower, which is the interaction.

</details>

*Last reviewed: 2026-12-16*

**Next** → [11.3 Monitoring and drift](monitoring-and-drift.md)
