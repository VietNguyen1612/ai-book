[Back to chapter](README.md) | [Back to book](../../README.md)

# 2.3 Time splits and leakage

Simulate deployment by placing later decisions in the test set. Only use features available at the prediction timestamp.

## Worked example

A resolution tag written on Tuesday can perfectly predict the team that closed a Monday ticket. Replaying the query against a Monday snapshot removes that shortcut. Exclude tickets whose outcomes were still unknown at training time.

## Check your understanding

How would you test performance on customers who have never appeared before?

*Last reviewed: 2026-12-16*

**Next** → [Chapter 2 lab](homework/questions.md)
