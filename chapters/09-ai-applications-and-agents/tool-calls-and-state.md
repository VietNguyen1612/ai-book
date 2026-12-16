[Back to chapter](README.md) | [Back to book](../../README.md)

# 9.2 Tool calls and state

Separate the proposed action from the application that executes it. Record the state after each completed step so a retry can resume safely.

## Worked example

A draft is created but the client times out. Reusing a stable operation ID lets the server return the existing draft on retry. A new ID on each attempt can create duplicates.

## Check your understanding

Which fields identify one operation across retries?

*Last reviewed: 2026-12-16*

**Next** → [9.3 Agent loops and stopping rules](agent-loops-and-stopping-rules.md)
