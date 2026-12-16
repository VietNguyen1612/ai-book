[Back to chapter](README.md) | [Back to book](../../README.md)

# 7.3 Pretraining and decoding

Next-token training rewards probability assigned to the observed continuation. During generation each selected token becomes part of the next input.

## Worked example

If two candidate tokens have odds 3 to 1, dividing their logits by temperature 0.5 squares those odds to 9 to 1. A sharper distribution can still favor an incorrect policy date.

## Check your understanding

Why might a deterministic decoder repeat the same factual mistake?

*Last reviewed: 2026-12-16*

**Next** → [Chapter 7 lab](homework/questions.md)
