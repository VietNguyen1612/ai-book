# Chapter 9 — AI Applications and Agents

Turn an answer generator into a bounded support workflow.

## Table of contents

### [9.1 Prompt design and structured outputs](prompt-design-and-structured-outputs.md)

Define the task, input fields, allowed outputs and examples. Validate the model response before downstream code uses it.

### [9.2 Tool calls and state](tool-calls-and-state.md)

Separate the proposed action from the application that executes it. Record the state after each completed step so a retry can resume safely.

### [9.3 Agent loops and stopping rules](agent-loops-and-stopping-rules.md)

Use a loop when the next observation genuinely affects the next step. Bound the number of calls, elapsed time and spending.

## Homework

[Practice can call](homework/questions.md)

[Back to book](../../README.md)
