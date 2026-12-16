# Chapter 9 — AI Applications and Agents

Turn an answer generator into a bounded support workflow.

## Why this chapter matters

Chapter 8 produced grounded answers. A real support assistant has to do more: return outputs that code can consume, look things up and act in other systems, and decide when to keep working and when to stop. Each of those steps introduces new failure modes, such as invented IDs, duplicated actions and runaway loops, that have nothing to do with model quality and everything to do with application design. This chapter treats the model as one untrusted component inside a system you control.

## What you will be able to do

- Write prompts as specifications and validate structured outputs, including references, before use.
- Define tools, keep authority in the application, and make side effects safe to retry with idempotency keys and persisted state.
- Choose between fixed workflows and agent loops, bound loops with budgets, and end every run with a deliberate outcome.

## Prerequisites

[Chapter 7](../07-transformers-and-language-models/README.md) on how models generate text, and [Chapter 8](../08-retrieval-augmented-generation/README.md) on retrieval, citations and abstention. Basic familiarity with JSON and HTTP APIs helps.

## Table of contents

### [9.1 Prompt design and structured outputs](prompt-design-and-structured-outputs.md)

Define the task, input fields, allowed outputs and examples. Validate the model response before downstream code uses it. Covers prompt anatomy, schema design, layered validation, bounded retries and versioning prompts.

### [9.2 Tool calls and state](tool-calls-and-state.md)

Separate the proposed action from the application that executes it. Record the state after each completed step so a retry can resume safely. Covers tool definitions, the propose/execute split, authorization, idempotency keys and retry policy.

### [9.3 Agent loops and stopping rules](agent-loops-and-stopping-rules.md)

Use a loop when the next observation genuinely affects the next step. Bound the number of calls, elapsed time and spending. Covers workflows versus agents, budgets, progress detection and terminal outcomes.

## Key terms

| Term | Meaning in this chapter |
|---|---|
| Structured output | Model response in a machine-readable format matching a schema |
| Enum | A closed set of allowed values for a field |
| Reference validation | Checking that cited IDs exist in the current request's inputs |
| Tool call | A structured action proposed by the model for the application to execute |
| Idempotency key | Caller-chosen ID that makes retries of one operation safe |
| Workflow state | Persisted record of completed steps and their results |
| Agent loop | Model repeatedly choosing actions based on observations |
| Budget | Limit on calls, time or spend per run |
| Terminal outcome | A named way a run ends, with a defined hand-off |

## Design principles

1. The model proposes and the application disposes. Authority, validation and execution live in code.
2. Every model output is untrusted input. Validate it as you would a request from the internet.
3. Every side effect is retry-safe. Persist the key before the first attempt.
4. Every loop is bounded, and every exit is named.
5. Every run leaves a trace: inputs, actions, results and outcome.

## Homework

[Practice can call](homework/questions.md)

[Back to book](../../README.md)
