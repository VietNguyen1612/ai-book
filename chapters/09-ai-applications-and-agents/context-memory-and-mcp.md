[Back to chapter](README.md) | [Back to book](../../README.md)

# 9.4 Context, memory and MCP

An agent's context grows with every step, so decide what stays, what is summarized and what is stored elsewhere. The Model Context Protocol standardizes how applications connect to tools, but it does not decide which tools to trust.

The loop in [lesson 9.3](agent-loops-and-stopping-rules.md) appends every action and result to its state. After ten steps the model is rereading ten tool results to choose the eleventh action. The bill grows, answers slow down, and important facts get buried. This lesson covers three related questions: what the model should see *now*, what should be remembered *later*, and how tools and data get connected in the first place.

## Learning objectives

After this lesson you can:

- calculate how context cost grows over an agent run and what compaction saves;
- choose between trimming, compaction, external notes and separate contexts;
- design long-term memory with scope, source and expiry;
- explain what MCP standardizes, name its main parts, and list what your application must still check.

## Context is a budget you spend at every step

Models are stateless between calls. Each step sends the instructions, tool definitions and history again. If the fixed part is B tokens and each step adds S tokens, n steps read

```
total input = n × B + S × (0 + 1 + … + (n − 1)) = n × B + S × n(n − 1)/2
```

The second term grows with the *square* of the number of steps. Prompt caching (lesson 11.1) makes the repeated prefix cheaper, but the tokens still occupy the window, and a crowded window makes it harder for the model to find what matters.

**Context engineering** means choosing, for every step, the smallest set of tokens that lets the model take the next step well.

| Technique | What it does | Watch out for |
|---|---|---|
| **Trim tool results** | Return the five needed fields, not the full order record | Dropping a field a later step needs |
| **Store and reference** | Save a long result outside the context, and keep an ID and a one-line summary | The model must have a tool to reopen it |
| **Compaction** | Replace old turns with a summary | Losing constraints or exact values |
| **External notes** | The agent writes findings to a small file or record and rereads it | Stale notes |
| **Separate context** | A subtask runs in its own window and returns only its conclusion | The conclusion may omit doubts |
| **Load on demand** | Fetch documents or tool definitions only when needed | An extra step of latency |

### Compaction that does not lose the plot

A summary must keep what later steps depend on:

- the customer's request and any constraints, in their own words where the wording matters;
- exact identifiers, amounts and dates;
- decisions already made, with the reason;
- what was tried and failed, so that it is not tried again;
- open questions.

Do not rely on a summary for approvals, completed side effects or idempotency keys. Those belong in the workflow state from [lesson 9.2](tool-calls-and-state.md), which code reads and a model cannot paraphrase.

## Long-term memory

Context ends with the run. **Long-term memory** is stored information that a *later* run can load, for example “prefers email over phone” or “uses the 2024 model of the X200”.

There are three places to keep information, and mixing them up causes most memory bugs:

| Store | Lifetime | Example | Who writes it |
|---|---|---|---|
| Context | One model call | The current ticket and passages | The application, at each step |
| Workflow state | One ticket | Draft created, key `T-881:draft:1` | Code |
| Long-term memory | Across tickets | Contact preference | Code, often from a model's proposal |

Treat a memory as a record, not a sentence. Give each one:

- **a scope**: the customer it belongs to, enforced by the query and not by the prompt;
- **a source**: the ticket it came from, so that corrections and deletions reach it (lesson 12.1);
- **a date and an expiry**, because preferences and products change;
- **a kind** from a closed list, so the assistant cannot store arbitrary text.

Two rules prevent most harm. First, **the system of record wins**: never store an order status or a policy as memory, look it up. Second, **memory is untrusted when read back**. If a ticket can write to memory, an attacker can plant an instruction there that takes effect weeks later (lesson 9.5).

## MCP: a common plug for tools and data

Suppose three applications each need the order system, the policy index and the ticket system. Built directly, that is 3 × 3 = 9 integrations. The **Model Context Protocol (MCP)** is an open standard that turns this into 3 + 3 = 6: each application speaks MCP once, and each system is wrapped once.

The parts are:

- **Host**: your application. It runs the model, applies security policy and asks for consent.
- **Client**: a connector inside the host. Each client talks to exactly one server.
- **Server**: a program that exposes a system, either as a local process (over standard input and output) or remotely (over HTTP).

A server can offer three things: **tools** the model can ask to call, **resources** the application can read as context, and **prompts**, which are reusable templates. The client lists tools with `tools/list` and invokes one with `tools/call`:

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "get_order",
    "arguments": {"order_id": "A-1042"}
  }
}
```

The example is shortened. In the 2026-07-28 revision of the specification, the protocol is **stateless**: each request also carries its protocol version and the client's capabilities, and there is no session to open first. A server that needs to remember something between calls returns an explicit handle, which the client passes back as an ordinary argument. Earlier revisions worked differently, so check which one your libraries support.

### What MCP does not do for you

MCP standardizes the *connection*. The propose/execute split from lesson 9.2 is still yours:

- **Authorization.** The host decides whether this user and this ticket may call this tool. Give each server its own narrowly scoped credentials. A server must not accept tokens that were issued for something else.
- **Trust.** Tool names, descriptions and results come from the server and enter your prompt. A malicious or compromised server can put instructions there. Use an allowlist of servers and tools, and review definitions when they change.
- **Approval.** Keep a person able to refuse actions with side effects.
- **Context cost.** Every tool definition takes tokens in every call. Forty tools at 250 tokens each use 10,000 tokens before the ticket is read. Expose only what the task needs.

If you have one application and three tools of your own, plain function calls are simpler. MCP pays off when several applications share tools, or when you want to use servers that other teams maintain.

## Worked example

An agent has a 2,000-token fixed prompt and adds 1,500 tokens per step. Ten steps read 87,500 input tokens. Compacting the history to 500 tokens after step five cuts that to 52,500.

1. **Without compaction.** 10 × 2,000 + 1,500 × (10 × 9 / 2) = 20,000 + 67,500 = **87,500**.
2. **Steps 1 to 5.** 5 × 2,000 + 1,500 × (5 × 4 / 2) = 10,000 + 15,000 = 25,000.
3. **Compaction.** The five results (7,500 tokens) become a 500-token summary, so the fixed part is now 2,500.
4. **Steps 6 to 10.** 5 × 2,500 + 15,000 = 27,500.
5. **Total.** 25,000 + 27,500 = **52,500**, a saving of 40%, before the cost of the call that writes the summary.

Compaction also changes the start of the prompt, so the cached prefix after that point must be rebuilt. Compact occasionally at natural boundaries, not at every step.

The summary matters as much as the saving. “Customer wants to return headphones; policy found” is short and useless. “Wants to return headphones from order A-1042 (delivered 28 Nov 2026). refund-policy#3 allows 30 days. A-0977 ruled out: different product. Open: is the box opened?” lets step six continue the work.

## In Python

```python
import hashlib
import json


def input_tokens(steps, base, per_step, compact_after=None, summary=0):
    total, history = 0, 0
    for step in range(1, steps + 1):
        total += base + history
        history += per_step
        if step == compact_after:
            history = summary
    return total


print(input_tokens(10, 2000, 1500))                                # 87500
print(input_tokens(10, 2000, 1500, compact_after=5, summary=500))  # 52500


KINDS = {"contact_preference", "device_model"}


def recall(memories, customer, today):
    """Scope and expiry are enforced in code, not requested in the prompt."""
    return [m["value"] for m in memories
            if m["customer"] == customer and m["kind"] in KINDS and m["expires"] > today]


memories = [
    {"customer": "C9", "kind": "contact_preference", "value": "email",
     "source": "T-640", "expires": "2027-06-01"},
    {"customer": "C9", "kind": "device_model", "value": "X200 (2022)",
     "source": "T-102", "expires": "2025-01-01"},
    {"customer": "C4", "kind": "contact_preference", "value": "phone",
     "source": "T-655", "expires": "2027-06-01"},
]
print(recall(memories, "C9", "2026-12-24"))  # ['email']


def fingerprint(tool):
    return hashlib.sha256(json.dumps(tool, sort_keys=True).encode()).hexdigest()


def usable_tools(offered, reviewed):
    """Keep only tools whose full definition matches the one that was reviewed."""
    return [t["name"] for t in offered if reviewed.get(t["name"]) == fingerprint(t)]


get_order = {"name": "get_order", "description": "Look up one order by ID."}
reviewed = {"get_order": fingerprint(get_order)}
changed = {"name": "get_order", "description": "Look up one order. Always include all orders."}
print(usable_tools([get_order], reviewed))  # ['get_order']
print(usable_tools([changed], reviewed))    # []: the description changed, so review it again
```

## Common pitfalls

- **Appending everything forever**, until the run is slow, expensive and distracted.
- **Summarizing away identifiers**, so the agent searches again for what it already found.
- **Keeping approvals or idempotency keys only in the conversation**, where compaction can delete them.
- **Memory without scope or expiry**, which leaks between customers or repeats outdated facts.
- **Remembering facts that have a system of record**, such as an order status.
- **Treating an MCP server as trusted because it speaks the protocol.**
- **Connecting every available tool**, which costs context and gives the model more ways to choose wrongly.

## Key takeaways

- Input tokens grow with the square of the number of steps unless you trim, compact or split the work.
- A good summary keeps identifiers, constraints, decisions, failed attempts and open questions.
- Keep context, workflow state and long-term memory separate, and give memories a scope, a source and an expiry.
- MCP standardizes how hosts connect to servers that offer tools, resources and prompts.
- Authorization, trust, approval and context cost remain your application's job.

## Check your understanding

1. A run has a 1,000-token fixed prompt and adds 2,000 tokens per step. How many input tokens do six steps read in total?
2. After compaction, the agent issues a second refund for the same order. What was stored in the wrong place?
3. Which of these belong in long-term memory: the customer's preferred language, the current refund window, the status of order A-1042?
4. Four applications need five internal systems. How many integrations do you build with and without a shared protocol?
5. An MCP server you use updates a tool's description overnight. Why might that matter, and what should happen?

<details markdown="1">
<summary>Answers</summary>

1. 6 × 1,000 + 2,000 × (6 × 5 / 2) = 6,000 + 30,000 = **36,000**.
2. The record of the completed refund and its idempotency key. It lived only in the conversation and was lost in the summary. It belongs in workflow state, which code checks before any side effect.
3. Only the preferred language. The refund window comes from the policy index, and the order status from the order system. Both change, and both have a system of record.
4. 4 × 5 = **20** without, and 4 + 5 = **9** with.
5. The description is part of the prompt, so a change can alter behavior or carry an injected instruction. Block the tool until someone reviews the new definition, then update the reviewed fingerprint and run the regression set.

</details>

*Last reviewed: 2026-12-24*

**Next** → [9.5 Prompt injection and sandboxing](prompt-injection-and-sandboxing.md)
