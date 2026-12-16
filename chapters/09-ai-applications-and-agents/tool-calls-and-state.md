[Back to chapter](README.md) | [Back to book](../../README.md)

# 9.2 Tool calls and state

Separate the proposed action from the application that executes it. Record the state after each completed step so a retry can resume safely.

A support assistant becomes much more useful when it can *do* things: look up an order, check a refund's status, create a draft reply, tag a ticket. Models do this through **tool calls**. The model proposes a structured action, and the application decides whether and how to execute it. This lesson covers how to define tools, who holds which permissions, and how to make actions safe to retry when networks fail, which they will.

## Learning objectives

After this lesson you can:

- define a tool with a name, a description and an input schema;
- explain the propose/execute split and where permissions and validation live;
- use idempotency keys so retries never duplicate side effects;
- persist workflow state so that a crashed or timed-out workflow resumes correctly.

## How tool calling works

1. The application sends the model the conversation plus a list of **tool definitions**: a name, a description and a JSON schema for the arguments.
2. The model responds either with text or with a **tool call**, such as `get_order(order_id="A-1042")`.
3. The **application** validates the call, checks permissions, executes it and sends the result back to the model.
4. The model continues, perhaps making another call or writing the final answer.

The model never executes anything itself. It produces a request, and your code is the only thing that touches real systems. That separation is the main safety boundary in an AI application.

### Defining good tools

```json
{
  "name": "create_draft_reply",
  "description": "Create an unsent draft reply on a ticket for an agent to review. Does not send anything to the customer.",
  "input_schema": {
    "type": "object",
    "properties": {
      "ticket_id": {"type": "string"},
      "body": {"type": "string", "maxLength": 4000},
      "evidence_ids": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["ticket_id", "body"]
  }
}
```

Guidelines:

- **Narrow tools beat general ones.** `create_draft_reply` is safer than `call_api(method, url, body)`.
- **Descriptions are instructions.** State what the tool does, what it does *not* do, and when to use it.
- **Separate reading from writing.** Read-only tools (`get_order`) can be called freely. Tools with side effects (`issue_refund`) need stricter checks and often human approval.

## The propose/execute split

| The model decides | The application decides |
|---|---|
| Which tool seems useful | Whether this user and ticket may use it |
| Argument values | Whether the arguments are valid and within limits |
| The order of steps | Whether this step needs human approval |
| | How to retry, and how to record what happened |

For example, the model may propose `issue_refund(amount=500)`. The application checks that the order exists, that it belongs to this customer, that 500 does not exceed the amount paid, that refunds over 100 require an agent's approval, and only then acts. Authorization must come from the application's knowledge of the user, *never* from anything the model or the ticket text claims.

## Idempotency

Networks fail in an ambiguous way: when a request times out, you do not know whether the server performed the action. Retrying blindly can perform it twice.

An operation is **idempotent** if performing it twice has the same effect as performing it once. Make side-effecting tools idempotent with an **idempotency key**: a unique ID chosen by the *caller* for one logical operation and sent with every attempt. The server stores the key with the result. A repeated key returns the stored result instead of acting again.

## Worked example

A draft is created but the client times out. Reusing a stable operation ID lets the server return the existing draft on retry. A new ID on each attempt can create duplicates.

Timeline with a stable key:

| Time | Client | Server |
|---|---|---|
| t0 | Generates key `T-881:draft:1` and saves it in workflow state | |
| t1 | `create_draft(key=T-881:draft:1)` | Creates draft D-55 and records key → D-55 |
| t2 | Times out before the response arrives | |
| t3 | Retries with the **same** key | Finds the key and returns D-55 without creating anything |
| t4 | Records D-55 in workflow state and continues | |

With a fresh random key per attempt, step t3 creates draft D-56, and the agent sees two near-identical drafts. For `issue_refund`, the customer is refunded twice.

The key must be **generated once and persisted before the first attempt**. A key generated inside the retry loop is no better than none.

## Persisting workflow state

A multi-step workflow, such as look up order, check policy, create draft, tag ticket, can crash between steps. Record state after each completed step:

```
workflow_id: wf-T-881
ticket_id:   T-881
step:        draft_created
completed:
  - get_order      → {"order_id": "A-1042", "region": "CA", ...}
  - search_policy  → ["refund-policy#3"]
  - create_draft   → {"draft_id": "D-55", "key": "T-881:draft:1"}
pending:
  - tag_ticket     (key: T-881:tag:1)
```

On restart, the worker loads the state, skips completed steps and resumes with `tag_ticket`, reusing its pre-assigned key. This also gives you an audit trail: what the assistant saw, what it did and in what order. That trail is invaluable when a customer disputes an action or when debugging (Chapter 11).

### Retry policy

- Retry **transient** failures (timeouts, rate limits, 5xx errors) with exponential backoff and jitter, up to a limit.
- Do **not** retry **permanent** failures (validation errors, permission denied, not found). Return them to the model or a human.
- Always retry side-effecting calls with the **same** idempotency key.

## In Python

```python
import uuid


class DraftService:
    """Server side: remembers idempotency keys."""
    def __init__(self):
        self.by_key, self.drafts = {}, []

    def create_draft(self, key, ticket_id, body):
        if key in self.by_key:
            return self.by_key[key]
        draft_id = f"D-{len(self.drafts) + 55}"
        self.drafts.append((draft_id, ticket_id, body))
        self.by_key[key] = draft_id
        return draft_id


class FlakyClient:
    """Client side: the first response is lost to a timeout."""
    def __init__(self, service):
        self.service, self.calls = service, 0

    def create_draft(self, **kwargs):
        self.calls += 1
        result = self.service.create_draft(**kwargs)
        if self.calls == 1:
            raise TimeoutError("response lost")
        return result


def run(state, client, fresh_key_each_try=False):
    if "draft_key" not in state:
        state["draft_key"] = f"{state['ticket_id']}:draft:1"  # persist before calling
    for _ in range(3):
        key = str(uuid.uuid4()) if fresh_key_each_try else state["draft_key"]
        try:
            state["draft_id"] = client.create_draft(
                key=key, ticket_id=state["ticket_id"], body="Hello...")
            return state
        except TimeoutError:
            continue


svc = DraftService()
print(run({"ticket_id": "T-881"}, FlakyClient(svc)), len(svc.drafts))  # 1 draft
svc = DraftService()
run({"ticket_id": "T-881"}, FlakyClient(svc), fresh_key_each_try=True)
print(len(svc.drafts))  # 2 drafts: a duplicate
```

## Common pitfalls

- **Letting the model's arguments carry authority**, for example trusting a `customer_id` the model supplies instead of the authenticated session.
- **Broad tools**, such as arbitrary SQL or HTTP, that make validation impossible.
- **Keys generated per attempt** instead of per operation.
- **State only in memory**, so a crash loses progress and forces a restart from scratch with new side effects.
- **Retrying permanent errors**, which wastes calls and hides the real problem.

## Key takeaways

- The model proposes tool calls. The application validates, authorizes and executes them.
- Keep tools narrow, describe them precisely, and treat side-effecting tools with extra care.
- Use a caller-chosen idempotency key, persisted before the first attempt, for every side-effecting operation.
- Persist workflow state after each step so retries resume safely and leave an audit trail.

## Check your understanding

1. Which fields identify one operation across retries?
2. Why should the idempotency key be generated before the first attempt rather than inside the retry loop?
3. The model calls `issue_refund(order_id="A-1042", amount=80)`. List three checks the application performs before executing it.
4. Which of these errors should be retried: a timeout, “order not found”, a rate-limit response, “amount exceeds order total”?

<details markdown="1">
<summary>Answers</summary>

1. A key derived from the workflow and step, for example ticket ID + action type + step sequence number (`T-881:draft:1`), or a UUID generated once and stored in the workflow state. Every retry of that logical operation sends the same key. A *new* logical operation (a second, different draft) gets a new key.
2. Because the first attempt may succeed on the server even if the client never hears back. Only if the retry carries the same key can the server recognize it as a repeat.
3. The order exists and belongs to the authenticated customer on this ticket. The amount is positive and does not exceed the refundable balance. The amount is within the automatic limit, or an agent has approved it. Also check that no refund with this idempotency key already exists.
4. Retry the timeout and the rate-limit response (with backoff). Do not retry “order not found” or “amount exceeds order total”. They are permanent and will fail again.

</details>

*Last reviewed: 2026-12-16*

**Next** → [9.3 Agent loops and stopping rules](agent-loops-and-stopping-rules.md)
