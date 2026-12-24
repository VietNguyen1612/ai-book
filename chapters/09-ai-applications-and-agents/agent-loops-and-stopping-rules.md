[Back to chapter](README.md) | [Back to book](../../README.md)

# 9.3 Agent loops and stopping rules

Use a loop when the next observation genuinely affects the next step. Bound the number of calls, elapsed time and spending.

An **agent** is a model in a loop: it chooses an action, observes the result and chooses again until it decides it is done. Loops are powerful when the path depends on what is discovered, for example when the order lookup reveals a region that changes which policy to search. They are also how costs explode and how systems get stuck. This lesson covers when to use a loop, how to bound it, and how to make every way it ends a deliberate outcome.

## Learning objectives

After this lesson you can:

- choose between a fixed workflow and an agent loop for a task;
- implement a loop with call, time and cost budgets;
- detect lack of progress and stop or change strategy;
- define terminal outcomes, including escalation to a human, for every path.

## Workflows versus agents

| | Fixed workflow | Agent loop |
|---|---|---|
| Steps | Decided in code in advance | Chosen by the model at run time |
| Best when | The path is known: classify → retrieve → draft | The next step depends on what was just learned |
| Predictability | High: easy to test, cost is known | Lower: varies per ticket |
| Failure mode | Cannot adapt to unusual cases | Wanders, repeats or overspends |

Start with a workflow. Introduce a loop only for the part of the task where observations really change the plan, and keep the rest fixed. Many “agents” in production are mostly workflows with one small decision loop inside.

## The loop

```
state = initial context (ticket, customer, allowed tools, budgets)
while True:
    if budget exhausted:          stop → escalate with state
    action = model.decide(state)
    if action is FINAL_ANSWER:     validate → stop
    if action is ASK_CUSTOMER:     send question → stop (resume on reply)
    if action is ESCALATE:         hand off → stop
    if action repeats without new information:  stop or change strategy
    result = application.execute(action)   # lesson 9.2: validate, authorize, idempotency
    state = state + action + result
```

Each iteration costs a model call (tokens, latency, money) and possibly a tool call. The loop must end in a small set of **terminal outcomes**, each with a defined next step for a human or the customer.

## Budgets

Set limits on several dimensions at once, because any one can run away:

| Budget | Example limit | Why |
|---|---|---|
| Model calls | 6 per ticket | Bounds latency and cost even if each call is cheap |
| Tool calls | 10 per ticket, 3 per tool | Prevents hammering one service |
| Wall-clock time | 60 seconds | Customers and agents are waiting |
| Spend | $0.05 per ticket | Protects against long contexts and large outputs |

Check budgets *before* each call, including whether the next call's expected cost fits in what remains, not only after overspending. When a budget runs out, stop and escalate with the state collected so far, so a human can pick up where the agent left off.

## Detecting lack of progress

Budgets cap the damage. Progress checks avoid wasting it:

- **Repeated actions.** The same tool with the same arguments, or results identical to an earlier call.
- **No new evidence.** Searches keep returning chunks already in the state.
- **Oscillation.** Alternating between two actions without converging.

When the loop detects one of these, it should stop or switch strategy, usually by asking for the missing information or escalating, rather than trying the same thing again.

## Worked example

An assistant searches twice and receives the same policy revision both times. If the missing condition is the purchase date, ask the customer for that date. Another identical search adds cost without evidence.

Trace the loop for “Can I still return my headphones?”:

| Step | Action | Observation | Assessment |
|---|---|---|---|
| 1 | `search_policy("headphones return")` | refund-policy#3 (rev 2026-09): 30 days from delivery | Need the delivery date |
| 2 | `get_order(customer)` | Two orders with headphones; ticket doesn't say which | Ambiguous |
| 3 | `search_policy("headphone return window")` | refund-policy#3 (same revision) | **No new information** |
| 4 | Progress check fires | | Stop searching |
| 5 | `ASK_CUSTOMER`: “Which order is this about, the one delivered 2 Nov or 28 Nov?” | | Terminal: waiting on the customer |

Step 3 was wasted: the policy was already known, and the missing fact was *which order*, which no search can answer. A good loop recognizes that the gap is customer-specific information and asks for it. When the customer replies, a new run resumes from the saved state (lesson 9.2) with the order chosen.

## Ending well

Every exit path should produce something useful:

| Outcome | What the customer or agent receives |
|---|---|
| Final answer | A validated draft with citations (lessons 8.3, 9.1) |
| Ask customer | One specific question naming the missing fact |
| Escalate | A hand-off note: what was tried, what was found, what is missing |
| Budget exhausted | The same hand-off note, flagged for review of why the budget ran out |
| Tool failure | The hand-off note plus the failing tool and error, and no further retries |

Log the outcome type for every run. A rising rate of “budget exhausted” or “tool failure” is an operational signal (Chapter 11).

## In Python

```python
def run_agent(decide, tools, budget_calls=6, budget_cost=0.05, cost_per_call=0.01):
    state, seen, spent = [], set(), 0.0
    for _ in range(budget_calls):
        if spent + cost_per_call > budget_cost:
            return "escalate", "spend budget exhausted", state
        action, args = decide(state)
        spent += cost_per_call
        if action in ("final_answer", "ask_customer", "escalate"):
            return action, args, state
        signature = (action, tuple(sorted(args.items())))
        result = tools[action](**args)
        if signature in seen or any(r == result for _, r in state):
            return "ask_customer", "which order is this about?", state
        seen.add(signature)
        state.append((signature, result))
    return "escalate", "call budget exhausted", state


tools = {"search_policy": lambda q: "refund-policy#3 rev 2026-09",
         "get_order": lambda customer: ["order 2 Nov", "order 28 Nov"]}
plan = iter([("search_policy", {"q": "headphones return"}),
             ("get_order", {"customer": "C9"}),
             ("search_policy", {"q": "headphone return window"})])
outcome, detail, trace = run_agent(lambda s: next(plan), tools)
print(outcome, "-", detail, "- steps:", len(trace))
```

The third search returns a result identical to an earlier one, so the loop stops and asks the customer instead of searching again.

## Common pitfalls

- **Using an agent where a workflow suffices**, which pays for unpredictability without benefit.
- **A single budget**, for example a call limit with no time or spend limit.
- **Silent exits.** A loop that ends with no outcome type, leaving a ticket in limbo.
- **Retrying the same failing action** because the model keeps proposing it.
- **Losing state on exit**, so a human or a resumed run starts from zero.

## Key takeaways

- Use loops only where observations change the next step, and keep the rest of the process fixed.
- Bound model calls, tool calls, time and spend, and check before each call.
- Detect repeated actions and unchanged results, and switch to asking or escalating.
- Every exit should be a named outcome with a useful hand-off and saved state.

## Check your understanding

1. How should the workflow end when a tool keeps timing out?
2. With a budget of 0.05 and calls costing 0.012 each, how many model calls can the loop make?
3. Give a task in the support desk that should be a fixed workflow, not an agent loop, and one that benefits from a loop.
4. Why compare tool *results*, not just tool *arguments*, when detecting lack of progress?

<details markdown="1">
<summary>Answers</summary>

1. After a bounded number of retries with backoff (lesson 9.2), stop calling that tool, end the run with a `tool failure` outcome, and escalate with the saved state, the tool name and the error. Do not let the model keep proposing the same call, and alert on repeated failures.
2. Four calls cost 0.048 and a fifth would bring the total to 0.060 > 0.05, so **4**.
3. Fixed workflow: routing a new ticket (classify, then retrieve, then draft, always in that order). Loop: investigating a disputed charge, where the order lookup may reveal a subscription, which leads to a subscription-history lookup, which may reveal a failed cancellation.
4. Different arguments can return the same information, for example two differently worded searches that hit the same chunk. Identical results mean nothing new was learned, whatever the query looked like.

</details>

*Last reviewed: 2026-12-16*

**Next** → [9.4 Context, memory and MCP](context-memory-and-mcp.md)
