# Chapter 11 — Inference and MLOps

Operate the service under changing traffic and data.

## Table of contents

### [11.1 Latency and batching](latency-and-batching.md)

Track queue time, time to first token and completion time separately. Batching spreads computation across requests but can add waiting time.

### [11.2 Versioning and rollouts](versioning-and-rollouts.md)

Version the model, tokenizer, instructions, index and application together. Keep a reproducible configuration for each experiment.

### [11.3 Monitoring and drift](monitoring-and-drift.md)

Monitor input mix and outcomes by segment. A change in inputs is a reason to investigate. Delayed labels help determine whether quality changed.

## Homework

[Practice latency ms](homework/questions.md)

[Back to book](../../README.md)
