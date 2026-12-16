[Back to chapter](README.md) | [Back to book](../../README.md)

# 11.1 Latency and batching

Track queue time, time to first token and completion time separately. Batching spreads computation across requests but can add waiting time.

## Worked example

At 40 output tokens per second, 200 additional tokens take five seconds after the first token. Cutting queue delay by 100 milliseconds helps responsiveness while shorter drafts can save seconds.

## Check your understanding

Which metric would a user notice first with streamed output?

*Last reviewed: 2026-12-16*

**Next** → [11.2 Versioning and rollouts](versioning-and-rollouts.md)
