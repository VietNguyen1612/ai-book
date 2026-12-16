[Back to chapter](README.md) | [Back to book](../../README.md)

# 7.1 Tokenization and context

Tokenizers divide text into units from a vocabulary. The prompt, retrieved passages and generated output compete for space in a shared context window.

## Worked example

With an 8,000-token window, 1,200 tokens of instructions and history plus 800 reserved for output leave 6,000 for evidence before formatting overhead. Measure the final serialized prompt with the deployed tokenizer.

## Check your understanding

Which messages should survive when a long conversation reaches the limit?

*Last reviewed: 2026-12-16*

**Next** → [7.2 Attention and position](attention-and-position.md)
